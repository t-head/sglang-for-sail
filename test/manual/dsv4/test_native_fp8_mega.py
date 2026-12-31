"""Exercise the PPU uniform KV gather and native FP8 Mega decode interface."""

import math
import unittest

import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    DeepseekV4MegaAttnBackend,
    pack_query,
)
from sglang.test.test_utils import CustomTestCase


class TestNativeMegaIntegration(CustomTestCase):
    def setUp(self):
        torch.manual_seed(733427905)

    @torch.inference_mode()
    def test_uniform_gather_strided_output(self):
        cache = (torch.randn(4, 64 * 512, device="cuda") * 0.3).to(torch.float8_e4m3fn)
        ids = torch.tensor([123, 0, 255, 67, 8], device="cuda", dtype=torch.int64)
        ids = ids.repeat_interleave(2)[::2]
        self.assertFalse(ids.is_contiguous())
        backing = torch.full(
            (5, 1, 528), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out = backing[:, :, :512]
        result = dequantize_k_cache_paged_dsv4(
            cache, ids, 64, out, KVLayout.UNIFORM_FP8
        )
        torch.testing.assert_close(
            result[:, 0].float(), cache.float().view(-1, 512)[ids], rtol=0, atol=0
        )
        self.assertTrue(torch.isnan(backing[:, :, 512:]).all())

    def case(self):
        tokens, heads = 4, 64
        q = (torch.randn(tokens, heads, 512, device="cuda") * 0.3).bfloat16()
        main = (torch.randn(4, 64, 1, 512, device="cuda") * 0.3).to(torch.float8_e4m3fn)
        extra = (torch.randn(4, 64, 1, 512, device="cuda") * 0.3).to(
            torch.float8_e4m3fn
        )
        ids = torch.randint(256, (tokens, 65), device="cuda", dtype=torch.int32)
        extra_ids = torch.randint(256, (tokens, 73), device="cuda", dtype=torch.int32)
        lengths = torch.tensor([65, 0, 20, 33], device="cuda", dtype=torch.int32)
        extra_lengths = torch.tensor([73, 0, 35, 0], device="cuda", dtype=torch.int32)
        ids[-1, 0] = -1
        sink = torch.randn(heads, device="cuda")
        angles = torch.cat(
            [torch.ones(8, 32, device="cuda"), torch.zeros(8, 32, device="cuda")], -1
        )
        backend = object.__new__(DeepseekV4MegaAttnBackend)
        backend.is_dsv41 = True
        backend.is_dspark_draft = False
        with envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
            backend._init_native_fp8()
        backend.softmax_scale = 512**-0.5
        backend._swa_interleaved = False
        args = dict(
            q=pack_query(q, heads),
            swa_k_cache=main,
            swa_page_indices=ids,
            positions=torch.arange(tokens, device="cuda", dtype=torch.int32),
            cos_sin_cache=angles,
            attn_sink=sink,
            swa_topk_lengths=lengths,
            extra_k_cache=extra,
            extra_indices=extra_ids,
            extra_topk_lengths=extra_lengths,
        )
        outputs = []
        for i in range(tokens):
            selected = []
            for cache, indices, length in [
                (main, ids, lengths),
                (extra, extra_ids, extra_lengths),
            ]:
                valid = indices[i, : int(length[i])].cpu().long()
                valid = valid[(valid >= 0) & (valid < 256)]
                selected.append(cache.float().view(-1, 512).cpu().double()[valid])
            kv = torch.cat(selected)
            query = q[i].to(torch.float8_e4m3fn).float().cpu().double()
            scores = query @ kv.T / math.sqrt(512)
            logits = torch.cat([scores, sink.cpu().double()[:, None]], -1)
            probabilities = logits.softmax(-1)[:, :-1]
            outputs.append(probabilities @ kv)
        expected = torch.stack(outputs)
        return backend, q, args, expected

    def check_output(self, result, expected):
        data, scales = result
        tokens = data.shape[0]
        decoded = (
            (data.float() * scales)
            .view(tokens, 8, 16, 8, 32)
            .permute(0, 1, 3, 2, 4)
            .reshape(tokens, 64, 512)
        )
        decoded = decoded.cpu().double()
        self.assertTrue(torch.isfinite(decoded).all())
        self.assertLess(float((decoded - expected).norm() / expected.norm()), 0.08)
        self.assertTrue((decoded[1] == 0).all())

    @torch.inference_mode()
    def test_native_decode(self):
        backend, _, args, expected = self.case()
        with envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
            self.check_output(backend._forward_mega_decode(**args), expected)

    @torch.inference_mode()
    def test_rotated_query_bridge(self):
        backend, _, args, _ = self.case()
        for name in (
            "q",
            "positions",
            "swa_page_indices",
            "extra_indices",
            "swa_topk_lengths",
            "extra_topk_lengths",
        ):
            tensor = args[name]
            args[name] = tensor.repeat(5, *(1,) * (tensor.ndim - 1))
        with envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
            expected = backend._forward_mega_decode(**args)
            # The fixture's RoPE is identity. Quantization retains the original
            # projection layout, so the wrapper only needs a metadata view.
            args["q"] = args["q"].to(torch.float8_e4m3fn)
            result = backend._forward_mega_decode(**args)
        for actual, reference in zip(result, expected):
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
            )


if __name__ == "__main__":
    unittest.main()

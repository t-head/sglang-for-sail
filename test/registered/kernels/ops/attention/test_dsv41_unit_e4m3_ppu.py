import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged_dsv4
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import SparsePrefillKVBuffer
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestUnitE4M3(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cuda"

    @unittest.skipUnless(
        torch.cuda.is_available() and "M890P" in torch.cuda.get_device_name(),
        "requires M890P FP8 gather",
    )
    def test_v41_unit_e4m3_gather_matches_rounded_bf16(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

        for layout in (KVLayout.V41_NEW, KVLayout.V41_FP4_NEW):
            with self.subTest(layout=layout):
                page = 32
                pool = torch.randint(
                    256, (3, page * layout.bytes_per_token),
                    device=self.device, dtype=torch.uint8,
                )
                ids = torch.tensor([32, 31, 32, 0, 65], device=self.device)
                bf = dequantize_k_cache_paged_dsv4(pool, ids, page, layout=layout)
                actual = dequantize_k_cache_paged_dsv4(
                    pool, ids, page, layout=layout, unit_e4m3=True
                )
                ref = bf.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
                ref.masked_fill_(bf.isnan(), 0x7F)
                self.assertTrue(torch.equal(actual.view(torch.uint8), ref))

    def test_capacity_and_prefix(self):
        buf = SparsePrefillKVBuffer(self.device)
        fp8 = torch.float8_e4m3fn
        key = (11, 22, 1)
        big, hit = buf.get_with_head(5, key, dtype=fp8)
        self.assertFalse(hit)
        for fmt, n in [(torch.bfloat16, 2), (fp8, 5)] * 2:
            x, hit = buf.get_with_head(n, key, dtype=fmt)
            self.assertFalse(hit)
            self.assertEqual(x.data_ptr(), big.data_ptr())
            self.assertEqual(x.shape, (n, 1, 512))
            self.assertTrue(buf.get_with_head(n, key, dtype=fmt)[1])
        buf.forget_head()
        self.assertFalse(buf.get_with_head(5, key, dtype=fp8)[1])
        bigger, hit = buf.get_with_head(6, key, dtype=fp8)
        self.assertFalse(hit)
        self.assertNotEqual(bigger.data_ptr(), big.data_ptr())

    def test_dispatch(self):
        for cp in (False, True):
            with self.subTest(cp=cp):
                self._exercise(cp)

    def _exercise(self, cp):
        obj = object.__new__(backend.DeepseekV4AttnBackend)
        obj.dsv4_prefill_backend = "flashmla_sparse_q8"
        obj._unit_e4m3_gather = True
        obj.head_dim_v = 512
        obj.softmax_scale = 0.1
        obj.sparse_prefill_kv_buffer = SparsePrefillKVBuffer(self.device)
        obj.shared_compressed_prefill_workspaces = {1: SparsePrefillKVBuffer(self.device)}
        ids = torch.zeros(1, dtype=torch.int32, device=self.device)
        indices = ids.view(1, 1)
        cache = NS(
            compressed={1: NS(dequantized_source=None)},
            swa_token_ids=ids,
            swa_page_size=1,
            c0_combined_indices=indices,
            c0_combined_lens=ids,
            layer_inputs=lambda *_: (ids, indices, ids),
        )
        obj.forward_metadata = NS(sparse_prefill_cache=cache)
        q = torch.zeros((1, 1, 64, 512), dtype=torch.bfloat16, device=self.device)
        extra, swa = q[0, :, :1], q[0, :, 1:2]
        pool = NS(
            get_swa_key_layout=lambda: backend.KVLayout.V41_NEW,
            get_swa_key_buffer_radix=lambda _: swa,
            get_extra_key_layout=lambda _: backend.KVLayout.V41_FP4_NEW,
            get_extra_key_buffer=lambda _: extra,
            source_layer_of=lambda _: 0,
            get_extra_key_page_size=lambda _: 1,
        )
        batch = NS(forward_mode=backend.ForwardMode.EXTEND,
                   _original_forward_mode=None, tbo_parent_token_range=None)
        parallel = NS(attn_dp_size=1 if cp else 8, attn_tp_size=1,
                      attn_cp_size=4 if cp else 1)
        calls = []

        def gather(src, table, *, out, unit_e4m3, **kwargs):
            self.assertEqual(unit_e4m3, out.dtype == torch.float8_e4m3fn)
            calls.append("swa" if src is swa else "extra")
            out.copy_(src.to(out.dtype))

        def attention(*, kv, **kwargs):
            return kv, None, None

        with (
            patch.dict(sys.modules, {"flash_mla": NS(flash_mla_sparse_quantized_fwd=attention)}),
            patch.object(backend, "is_cp_active", return_value=cp),
            patch.object(backend, "get_parallel", return_value=parallel),
            patch.object(backend, "get_spec", return_value=NS(speculative_algorithm=None)),
            patch.object(backend, "check_cuda_graph_backend", return_value=True),
            patch.object(backend, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(backend, "use_dsv4_q8kv8_sparse_prefill", return_value=True),
            patch.object(backend, "_q8kv8_ppu_supported", return_value=True),
            patch.object(backend, "dequantize_k_cache_paged_dsv4", side_effect=gather),
            patch.object(backend.envs.SGLANG_OPT_DSV41_DP_Q8_KV_GATHER, "get", return_value=True),
        ):
            for layer, ratio, val, expected, reads in (
                (0, 1, 2, [2, 3], ["extra", "swa"]),
                (1, 1, 4, [2, 5], ["swa"]),
                (0, 1, 6, [6, 7], ["extra", "swa"]),
                (1, 0, 8, [9], ["swa"]),
                (0, 4, 10, [10, 11], ["extra", "swa"]),
            ):
                calls.clear()
                extra.fill_(val)
                swa.fill_(val + 1)
                out = obj._forward_prefill_sparse(q, layer, ratio, batch, pool, NS(), ids)
                direct = ratio == 1 or (not cp and ratio == 0)
                self.assertEqual(out.dtype, torch.float8_e4m3fn if direct else torch.bfloat16)
                self.assertEqual(out.float()[:, 0, 0].tolist(), expected)
                self.assertEqual(calls, reads)


if __name__ == "__main__":
    unittest.main()

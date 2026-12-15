"""PPU bytewise regression tests for native FP8 prefill query preparation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.kvcache import ppu_mla_fp8 as mla_cache
from sglang.kernels.ops.quantization import ppu_mla_q_fp8 as mla_fp8
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="stage-a-test-1-gpu-ppu")


def with_layout(q, layout):
    if layout == "contiguous":
        return q.contiguous()
    rows = q.shape[0]
    if layout == "feature_stride":
        backing = torch.empty((rows, 64, 1152), device=q.device, dtype=q.dtype)
        view = backing[:, :, ::2]
    elif layout == "token_head_transpose":
        backing = torch.empty((64, rows, 576), device=q.device, dtype=q.dtype)
        view = backing.transpose(0, 1)
    elif layout == "head_feature_transpose":
        backing = torch.empty((rows, 576, 64), device=q.device, dtype=q.dtype)
        view = backing.transpose(1, 2)
    else:
        raise ValueError(layout)
    view.copy_(q)
    return view


@unittest.skipUnless(is_sail() and get_device_sm() == 89, "Requires an M890 PPU")
class TestPPUFP8QueryPrepare(CustomTestCase):
    def assert_matches_reference(self, q):
        actual = mla_fp8.prepare_q(q)
        expected = q.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.assertEqual(actual.shape, q.shape)
        self.assertEqual(actual.device, q.device)
        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertTrue(actual.is_contiguous())
        self.assertTrue(
            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        )

    def test_all_bf16_bit_patterns_and_layouts(self):
        # Two rows hold all 65536 BF16 bit patterns, including NaNs and infinities.
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        q = bits.view(torch.bfloat16).repeat(2)[: 2 * 64 * 576]
        q = q.reshape(2, 64, 576).to("cuda")
        for layout in (
            "contiguous",
            "feature_stride",
            "token_head_transpose",
            "head_feature_transpose",
        ):
            with self.subTest(layout=layout):
                self.assert_matches_reference(with_layout(q, layout))

    def test_empty_and_production_sizes(self):
        torch.manual_seed(261028)
        for rows, layout in (
            (0, "contiguous"),
            (1024, "feature_stride"),
            (8192, "contiguous"),
        ):
            with self.subTest(rows=rows, layout=layout):
                q = torch.randn((rows, 64, 576), device="cuda", dtype=torch.bfloat16)
                self.assert_matches_reference(with_layout(q, layout))

    def test_invalid_input_rejected(self):
        with self.assertRaises(TypeError):
            mla_fp8.prepare_q(None)
        with self.assertRaises(ValueError):
            mla_fp8.prepare_q(torch.empty((2, 64, 576), dtype=torch.bfloat16))
        with self.assertRaises(TypeError):
            mla_fp8.prepare_q(torch.empty((2, 64, 576), device="cuda"))
        with self.assertRaises(ValueError):
            mla_fp8.prepare_q(
                torch.empty((2, 64, 512), device="cuda", dtype=torch.bfloat16)
            )

    def test_packed_pool_conversion_matches_independent_reference(self):
        count = 192
        rows = torch.arange(count, device="cuda")
        features = torch.arange(512, device="cuda")
        latent = (((rows[:, None] * 3 + features) % 31 - 15) / 4).to(
            torch.float8_e4m3fn
        )
        scales = (rows[:, None] % 7 + 1) * torch.tensor(
            [0.125, 0.25, 0.5, 0.75], device="cuda"
        )
        rope = (((rows[:, None] * 11 + features[:64]) % 95 - 47) / 7).to(torch.bfloat16)
        packed = torch.empty((count, 1, 656), device="cuda", dtype=torch.float8_e4m3fn)
        packed[:, 0, :512].copy_(latent)
        packed[:, 0, 512:528].view(torch.float32).copy_(scales)
        packed[:, 0, 528:].view(torch.bfloat16).copy_(rope)

        reference = torch.cat(
            (latent.float() * scales.repeat_interleave(128, dim=1), rope.float()),
            dim=1,
        ).to(torch.float8_e4m3fn)
        actual = mla_cache.convert_pool(packed)
        torch.testing.assert_close(
            actual[:, 0].view(torch.uint8), reference.view(torch.uint8)
        )

    def test_prefill_api_and_eager_eligibility(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.ppu.attention import native_flash_mla
        from sglang.srt.layers.attention.dsa import dsa_prefill_cuda_graph
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.runner_utils.prefill_graph import (
            prefill_graph_scope,
        )

        backend = SimpleNamespace(
            _indexer_is_draft_worker=False,
            forward_metadata=None,
            dsa_kv_cache_store_fp8=True,
            dsa_prefill_impl="flashmla_kv",
            dsa_decode_impl="flashmla_kv",
            device_capability=(8, 9),
            physical_page_size=64,
            attn_dcp_size=1,
            dsa_index_kpool=1,
            dsa_index_topk=2048,
            kv_cache_dim=656,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_q_heads=64,
            hisparse_coordinator=None,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        q = torch.empty((1024, 64, 576), dtype=torch.bfloat16, device="meta")
        kv = torch.empty((64, 1, 656), dtype=torch.float8_e4m3fn, device="meta")
        indices = torch.empty((1024, 2048), dtype=torch.int32, device="meta")
        api = Mock(__name__="test_flashmla")
        output = Mock()
        api.flash_mla_sparse_quantized_fwd.return_value = (output, None, None)

        def run(query=q, cache=kv):
            return native_flash_mla.try_prefill(
                api, backend, batch, query, cache, indices, 0.1, 512
            )

        with (
            get_parallel().override(attn_cp_size=1, attn_tp_rank=0),
            patch.object(native_flash_mla, "get_api", return_value=api) as load,
            patch.object(mla_cache, "convert_pool") as convert,
            patch.object(mla_fp8, "prepare_q"),
        ):
            flag = envs.SGLANG_SAIL_ENABLE_FLASHMLA_NATIVE_PREFILL
            with flag.override(False):
                self.assertIsNone(native_flash_mla.get_prefill_api(backend))
                load.assert_not_called()
            with flag.override(True):
                self.assertIs(native_flash_mla.get_prefill_api(backend), api)
                with patch.object(backend, "physical_page_size", 32):
                    self.assertIsNone(native_flash_mla.get_prefill_api(backend))
            self.assertIs(run(), output.unsqueeze.return_value)
            convert.assert_called_once_with(kv)
            convert.reset_mock()

            self.assertIsNone(run(query=q[:1023]))
            self.assertIsNone(run(cache=kv[..., :640]))
            oversized = torch.empty((1_500_032, 1, 656), dtype=kv.dtype, device="meta")
            self.assertIsNone(run(cache=oversized))
            with prefill_graph_scope(full_graph=True):
                self.assertIsNone(run())
            with patch.object(
                dsa_prefill_cuda_graph,
                "_is_in_piecewise_or_breakable_cuda_graph",
                return_value=True,
            ):
                self.assertIsNone(run())
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                self.assertIsNone(run())
            convert.assert_not_called()

    def test_native_prefill_matches_original_q_conversion(self):
        try:
            import flash_mla as api
        except ModuleNotFoundError as error:
            if error.name != "flash_mla":
                raise
            self.skipTest("optional PPU native FlashMLA package is not installed")
        if not hasattr(api, "flash_mla_sparse_quantized_fwd"):
            self.skipTest("installed FlashMLA lacks PPU native FP8 prefill")
        from sglang.srt.hardware_backend.ppu.attention import native_flash_mla
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        q = torch.randn((1024, 64, 576), device="cuda", dtype=torch.bfloat16)
        packed = torch.empty((4096, 1, 656), device="cuda", dtype=torch.float8_e4m3fn)
        rows = packed[:, 0, :]
        latent = torch.randn((4096, 512), device="cuda").to(torch.float8_e4m3fn)
        rows[:, :512].view(torch.uint8).copy_(latent.view(torch.uint8))
        rows[:, 512:528].view(torch.float32).fill_(1.0)
        rope = torch.randn((4096, 64), device="cuda", dtype=torch.bfloat16)
        rows[:, 528:656].view(torch.bfloat16).copy_(rope)
        indices = torch.randint(0, 4096, (1024, 2048), device="cuda", dtype=torch.int32)
        backend = SimpleNamespace(_indexer_is_draft_worker=False, forward_metadata=None)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        args = (api, backend, batch, q, packed, indices, 1.0 / (576**0.5), 512)

        def original(x):
            return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

        with (
            torch.inference_mode(),
            get_parallel().override(attn_cp_size=1, attn_tp_rank=0),
        ):
            with patch.object(mla_fp8, "prepare_q", side_effect=original):
                expected = native_flash_mla.try_prefill(*args)
            actual = native_flash_mla.try_prefill(*args)

        self.assertEqual(actual.shape, (1024, 1, 64, 512))
        self.assertTrue(
            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        )


if __name__ == "__main__":
    unittest.main()

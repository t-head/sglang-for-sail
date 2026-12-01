"""PPU bytewise regression tests for native FP8 prefill query preparation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa import ppu_mla_fp8 as mla_fp8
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
        backend = SimpleNamespace(_indexer_is_draft_worker=False)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        parallel = SimpleNamespace(attn_cp_size=1, attn_tp_rank=0)
        args = (api, backend, batch, q, packed, indices, 1.0 / (576**0.5), 512)

        def original(x):
            return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

        with (
            torch.inference_mode(),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch(
                "sglang.srt.model_executor.runner.get_is_capture_mode",
                return_value=False,
            ),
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

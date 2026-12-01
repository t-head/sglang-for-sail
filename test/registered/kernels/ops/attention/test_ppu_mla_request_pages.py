"""PPU coverage for request-page marking, conversion, and routing."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.dsa.ppu_mla_request_pages import mark_request_pages
from sglang.kernels.ops.kvcache import ppu_mla_fp8, ppu_mla_request_pages
from sglang.kernels.ops.quantization import ppu_mla_q_fp8
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.ppu.attention import (
    flashmla_request_pages,
    native_flash_mla,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec, get_parallel
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="stage-a-test-1-gpu-ppu")


@unittest.skipUnless(is_sail() and get_device_sm() == 89, "Requires an M890 PPU")
class TestFlashMLARequestPageKernels(CustomTestCase):
    def _convert_fragmented_pages(self):
        count = 8 * 64
        row = torch.arange(count, device="cuda")[:, None]
        feature = torch.arange(512, device="cuda")[None, :]
        packed = torch.empty((count, 1, 656), device="cuda", dtype=torch.float8_e4m3fn)
        packed[:, 0, :512].copy_(((row * 3 + feature) % 29 - 14) / 8)
        scale = torch.tensor([0.125, 0.25, 0.5, 1.25], device="cuda")
        packed[:, 0, 512:528].view(torch.float32).copy_((row % 5 + 1) * scale)
        packed[:, 0, 528:].view(torch.bfloat16).copy_(
            ((row * 5 + feature[:, :64]) % 63 - 31) / 9
        )
        packed_bytes = packed.view(torch.uint8).clone()

        # Page 3 crosses the 1024-entry program boundary. Invalid slots include
        # sentinels and two different out-of-range page numbers.
        ids = (
            [7 * 64, -1, count]
            + [3 * 64] * 1024
            + [
                64,
                7 * 64 + 17,
                3 * 64 + 3,
                -7,
                count + 64,
                5 * 64 + 9,
            ]
        )
        table = torch.tensor([ids], dtype=torch.int32, device="cuda")
        flags = mark_request_pages(table, count)
        expected_flags = torch.tensor(
            [0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32, device="cuda"
        )
        torch.testing.assert_close(flags, expected_flags)
        output = ppu_mla_request_pages.convert_request_pages(packed, flags)
        full = ppu_mla_fp8.convert_pool(packed)
        selected = flags.bool().repeat_interleave(64)
        torch.testing.assert_close(
            output.view(torch.uint8)[selected], full.view(torch.uint8)[selected]
        )
        torch.testing.assert_close(packed.view(torch.uint8), packed_bytes)
        return full, output, table

    def test_flags_and_conversion_match_full_pool(self):
        self._convert_fragmented_pages()

    def test_attention_matches_full_pool(self):
        api = native_flash_mla.get_api()
        if api is None:
            self.skipTest("Requires the optional native FlashMLA wheel")
        full, output, table = self._convert_fragmented_pages()
        candidates = table[0, (table[0] >= 0) & (table[0] < full.shape[0])].contiguous()
        positions = torch.arange(2048, device="cuda") % candidates.numel()
        indices = candidates[positions][None, None, :].expand(64, 1, -1).contiguous()
        q = ppu_mla_q_fp8.prepare_q(
            torch.randn((64, 64, 576), device="cuda", dtype=torch.bfloat16)
        )
        args = dict(
            q=q,
            indices=indices,
            sm_scale=576**-0.5,
            d_v=512,
            quantization=api.QuantizedAttentionConfig(q_scale=1.0, kv_scale=1.0),
            attn_sink=None,
            topk_length=None,
            compute_aux=False,
            trusted_full_topk=False,
        )
        expected, _, _ = api.flash_mla_sparse_quantized_fwd(kv=full, **args)
        actual, _, _ = api.flash_mla_sparse_quantized_fwd(kv=output, **args)
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8))

    def test_invalid_public_layouts_are_rejected(self):
        table = torch.zeros((1, 4), device="cuda", dtype=torch.int32)
        packed = torch.empty((128, 1, 656), device="cuda", dtype=torch.float8_e4m3fn)
        flags = torch.zeros(2, device="cuda", dtype=torch.int32)
        for bad_table, count in (
            (table, 65),
            (table, -64),
            (table.flatten(), 128),
            (table.expand(2, -1), 128),
            (table[:, ::2], 128),
            (table.cpu(), 128),
            (table.long(), 128),
        ):
            with (
                self.subTest(table=bad_table.shape, count=count),
                self.assertRaises(ValueError),
            ):
                mark_request_pages(bad_table, count)
        with self.assertRaises(ValueError):
            ppu_mla_request_pages.convert_request_pages(packed[..., :640], flags)
        for bad_flags in (
            flags[:1],
            flags.long(),
            flags.cpu(),
            flags.expand(2, -1)[:, 0],
        ):
            with self.subTest(flags=bad_flags.shape), self.assertRaises(ValueError):
                ppu_mla_request_pages.convert_request_pages(packed, bad_flags)
        self.assertEqual(mark_request_pages(table[:, :0], 128).tolist(), [0, 0])
        self.assertEqual(
            ppu_mla_request_pages.convert_request_pages(packed[:0], flags[:0]).shape,
            (0, 1, 576),
        )

    def test_qualified_metadata_selects_pages_and_guards_fallback(self):
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata

        q = torch.empty((8192, 64, 576), dtype=torch.bfloat16, device="cuda")
        kv = torch.empty((128, 1, 656), dtype=torch.float8_e4m3fn, device="cuda")
        indices = torch.empty((8192, 2048), dtype=torch.int32, device="cuda")
        seq_cpu = torch.tensor([8256], dtype=torch.int64)
        seq_lens = seq_cpu.cuda()
        table = torch.zeros((1, 8256), dtype=torch.int32, device="cuda")
        length_i32 = seq_lens.to(torch.int32)
        cu_lens = torch.tensor([0, 8192], dtype=torch.int32, device="cuda")
        metadata = DSAMetadata(
            page_size=64,
            cache_seqlens_int32=length_i32,
            max_seq_len_q=8192,
            max_seq_len_k=8256,
            cu_seqlens_q=cu_lens,
            cu_seqlens_k=cu_lens,
            page_table_1=table,
            real_page_table=table[:, ::64],
            dsa_cache_seqlens_int32=length_i32,
            dsa_cu_seqlens_q=cu_lens,
            dsa_cu_seqlens_k=cu_lens,
            dsa_extend_seq_lens_list=[8192],
            dsa_seqlens_expanded=length_i32,
            indexer_seq_lens_cpu=seq_cpu,
            indexer_seq_lens=seq_lens,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            attn_cp_metadata=None,
            seq_lens_cpu=seq_cpu,
            seq_lens=seq_lens,
            extend_prefix_lens_cpu=[64],
            extend_seq_lens_cpu=[8192],
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device="cuda"),
        )
        api = Mock(__name__="test_flashmla")
        api.flash_mla_sparse_quantized_fwd.return_value = (Mock(), None, None)
        backend = SimpleNamespace(
            forward_metadata=metadata,
            _ppu_native_flashmla=api,
            _indexer_is_draft_worker=False,
            use_mha=False,
            use_fused_topk=True,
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
            dsa_topk_backend=Mock(is_sgl_kernel=Mock(return_value=True)),
            get_topk_transform_method=Mock(return_value=TopkTransformMethod.PAGED),
            token_to_kv_pool=SimpleNamespace(size=64, page_size=64),
            req_to_token_pool=SimpleNamespace(req_to_token=table),
        )
        disabled = CudaGraphConfig(prefill=PhaseConfig(backend=Backend.DISABLED))
        full_graph = CudaGraphConfig(prefill=PhaseConfig(backend=Backend.FULL))
        flag = envs.SGLANG_SAIL_ENABLE_FLASHMLA_PREFILL_REQUEST_PAGES
        with (
            get_context().override_server_args(tp_size=2, cuda_graph_config=disabled),
            get_parallel().override(attn_tp_rank=0),
            flag.override(True),
            patch.object(ppu_mla_q_fp8, "prepare_q"),
            patch.object(ppu_mla_fp8, "convert_pool") as full,
            patch.object(ppu_mla_request_pages, "convert_request_pages") as pages,
        ):

            def record():
                flashmla_request_pages.record_paged_topk(batch, metadata, indices, 5)

            record()
            select_args = api, backend, batch, q, kv, indices, 512, 5
            self.assertIs(
                flashmla_request_pages.select_request_table(*select_args), table
            )
            self.assertIsNone(flashmla_request_pages.select_request_table(*select_args))

            def run():
                native_flash_mla.try_prefill(
                    api, backend, batch, q, kv, indices, 0.1, 512, layer_id=5
                )
                return api.flash_mla_sparse_quantized_fwd.call_args.kwargs["kv"]

            record()
            self.assertIs(run(), pages.return_value)
            self.assertEqual(pages.call_count, 1)
            full.assert_not_called()
            self.assertIs(run(), full.return_value)
            for guard in (
                get_context().override_server_args(
                    tp_size=1, cuda_graph_config=disabled
                ),
                get_exec().graph.override(cuda_graph_config=full_graph),
                patch.object(batch, "extend_prefix_lens_cpu", [0]),
                patch.object(batch, "req_pool_indices", batch.req_pool_indices.int()),
            ):
                record()
                with guard:
                    self.assertIs(run(), full.return_value)
            self.assertEqual(full.call_count, 5)
            self.assertEqual(pages.call_count, 1)


if __name__ == "__main__":
    unittest.main()

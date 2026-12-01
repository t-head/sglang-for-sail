"""Regression tests for request-page Prefill provenance and fallback."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.kernels.ops.kvcache import ppu_mla_fp8
from sglang.kernels.ops.quantization import ppu_mla_q_fp8
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.ppu.attention import (
    flashmla_request_pages,
    native_flash_mla,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

KERNEL_MODULE = "sglang.kernels.ops.attention.dsa.ppu_mla_request_pages"


class TestPPUFlashMLARequestPages(CustomTestCase):
    def setUp(self):
        self.batch = SimpleNamespace(batch_size=1, forward_mode=ForwardMode.EXTEND)
        self.indices = torch.empty((8192, 2048), dtype=torch.int32, device="meta")
        self.table = torch.empty((1, 40960), dtype=torch.int32, device="meta")
        self.metadata = Mock(page_table_1=self.table)
        self.stream = SimpleNamespace(cuda_stream=31)

    def record(self):
        flashmla_request_pages.record_paged_topk(
            self.batch, self.metadata, self.indices, layer_id=5
        )

    def consume(self, metadata=None, indices=None, layer_id=5):
        return flashmla_request_pages._consume_source(
            self.batch,
            self.metadata if metadata is None else metadata,
            self.indices if indices is None else indices,
            layer_id,
        )

    def test_paged_source_can_be_consumed_once(self):
        with patch.object(torch.cuda, "current_stream", return_value=self.stream):
            self.record()
            self.assertTrue(self.consume())
            self.assertFalse(self.consume())

    def test_metadata_indices_layer_and_stream_must_match(self):
        with patch.object(torch.cuda, "current_stream", return_value=self.stream):
            for kwargs in (
                {"metadata": Mock(page_table_1=self.table)},
                {"indices": self.indices.view_as(self.indices)},
                {"layer_id": 6},
            ):
                with self.subTest(kwargs=kwargs):
                    self.record()
                    self.assertFalse(self.consume(**kwargs))
                    self.assertFalse(self.consume())
            self.record()
            self.stream.cuda_stream = 32
            self.assertFalse(self.consume())
            self.record()
            self.metadata.page_table_1 = self.table.view_as(self.table)
            self.assertFalse(self.consume())

    def test_replicated_paged_transform_records_only_its_local_table(self):
        metadata = SimpleNamespace(
            attn_metadata=self.metadata,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=Mock(is_sgl_kernel=Mock(return_value=True)),
            force_unfused_topk=False,
            packed_extend_topk=False,
        )

        def record():
            flashmla_request_pages.record_replicated_paged_topk(
                self.batch, metadata, self.indices, 5
            )

        with patch.object(torch.cuda, "current_stream", return_value=self.stream):
            with envs.SGLANG_DSA_FUSE_TOPK.override(True):
                record()
                self.assertTrue(self.consume())
                for attr, value in (
                    ("force_unfused_topk", True),
                    ("packed_extend_topk", True),
                    ("topk_transform_method", TopkTransformMethod.RAGGED),
                    ("topk_backend", Mock(is_sgl_kernel=Mock(return_value=False))),
                    ("attn_metadata", None),
                ):
                    with self.subTest(attr=attr), patch.object(metadata, attr, value):
                        record()
                        self.assertFalse(self.consume())
            with envs.SGLANG_DSA_FUSE_TOPK.override(False):
                record()
                self.assertFalse(self.consume())

    def test_default_off_and_unconfirmed_source_use_full_pool(self):
        api = Mock(__name__="test_flashmla")
        result = Mock()
        api.flash_mla_sparse_quantized_fwd.return_value = (result, None, None)
        backend = Mock(_indexer_is_draft_worker=False, forward_metadata=self.metadata)
        q = torch.empty((8192, 64, 576), dtype=torch.bfloat16, device="meta")
        packed = torch.empty((64, 1, 656), dtype=torch.float8_e4m3fn, device="meta")
        flat = Mock()
        with (
            patch.dict(sys.modules, {KERNEL_MODULE: None}),
            get_parallel().override(attn_cp_size=1),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(ppu_mla_fp8, "convert_pool", return_value=flat) as convert,
            patch.object(ppu_mla_q_fp8, "prepare_q"),
            patch.object(native_flash_mla, "_log_once") as log,
        ):
            for enabled in (False, True):
                with (
                    self.subTest(enabled=enabled),
                    envs.SGLANG_SAIL_ENABLE_FLASHMLA_PREFILL_REQUEST_PAGES.override(
                        enabled
                    ),
                ):
                    convert.reset_mock()
                    returned = native_flash_mla.try_prefill(
                        api,
                        backend,
                        self.batch,
                        q,
                        packed,
                        self.indices,
                        0.1,
                        512,
                        layer_id=5,
                    )
                    convert.assert_called_once_with(packed)
                    self.assertIs(returned, result.unsqueeze.return_value)
                    self.assertIs(
                        api.flash_mla_sparse_quantized_fwd.call_args.kwargs["kv"], flat
                    )
                    self.assertEqual(log.call_args.args[0], "FP8 sparse prefill")


if __name__ == "__main__":
    unittest.main()

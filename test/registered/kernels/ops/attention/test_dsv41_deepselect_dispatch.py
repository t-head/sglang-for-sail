"""Dispatch regression for the optional PPU DeepSelect paged wheel API."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention import deep_select
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4 import indexer
from sglang.srt.layers.attention.dsv4.v41_indexer import (
    full_topk,
    scoring,
    sparse_table,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


class TestDeepSelectDispatch(CustomTestCase):
    def test_full_paged_verify_and_decode_dispatch(self):
        page_table = torch.arange(12, dtype=torch.int32).view(4, 3)
        lengths = torch.tensor([0, 7, 16, 24], dtype=torch.int32)
        output = torch.empty((4, 4), dtype=torch.int32)
        backend = full_topk.FullTopKIndexer(
            token_to_kv_pool=None,
            req_to_token=None,
            use_deep_gemm_prefill=False,
            use_deep_gemm_decode=True,
        )
        for chunked in (False, True):
            for verify in (False, True):
                with self.subTest(chunked=chunked, verify=verify):
                    chunks = ((slice(0, 2), None), (slice(2, 4), None))
                    metadata = SimpleNamespace(
                        deep_gemm_metadata=[None, None] if chunked else None,
                        topk_metadata_chunks=None,
                        row_chunks=lambda: iter(chunks),
                        use_topk_v2=False,
                        max_compressed_seq_len=24,
                        compressed_seq_lens=lengths,
                        page_table=page_table,
                        compressed_page_size=8,
                    )
                    data = SimpleNamespace(
                        paged_logits_args=lambda meta, rows=slice(None): (
                            None,
                            meta.compressed_seq_lens[rows],
                            None,
                            None,
                        ),
                        k_cache=None,
                        weights=torch.zeros(4),
                    )
                    inputs = SimpleNamespace(
                        is_verify=verify,
                        paged_metadata=metadata,
                        out_page_indices=output,
                    )
                    fused = Mock(side_effect=lambda *args, **kw: kw["output_idx"])
                    with (
                        patch.object(indexer, "is_sail", return_value=True),
                        envs.SGLANG_OPT_DSV41_TOPK_V2.override(True),
                        patch.object(
                            full_topk, "get_deep_gemm_decode_data", return_value=data
                        ),
                        patch.object(
                            full_topk,
                            "deep_gemm_fp4_paged_mqa_logits",
                            side_effect=lambda q, kv, w, lens, *args, **kw: torch.empty(
                                (len(lens), 24), dtype=torch.bfloat16
                            ),
                        ),
                        patch.object(
                            deep_select, "_wheel_available", return_value=True
                        ) as wheel,
                        patch.object(
                            deep_select,
                            "_wheel_fused_page_transform",
                            return_value=fused,
                        ) as feature,
                        patch.object(
                            deep_select, "_wheel_scores", side_effect=lambda x: x
                        ),
                        patch.object(deep_select, "_wheel_page_transform") as legacy,
                        patch.object(indexer, "topk_transform_paged_bf16_v2") as decode,
                    ):
                        count = 2 if chunked else 1
                        backend.topk_decode(inputs)
                        self.assertEqual(fused.call_count, count)
                        decode.assert_not_called()
                        legacy.assert_not_called()
                        rows_list = (
                            [rows for rows, _ in chunks] if chunked else [slice(None)]
                        )
                        for rows, call in zip(
                            rows_list, fused.call_args_list, strict=True
                        ):
                            self.assertEqual(
                                call.kwargs["output_idx"].data_ptr(),
                                output[rows].data_ptr(),
                            )
                            torch.testing.assert_close(
                                call.kwargs["page_table"], page_table[rows]
                            )
                            torch.testing.assert_close(
                                call.kwargs["end"], lengths[rows]
                            )
                        feature.return_value = None
                        fused.reset_mock()
                        backend.topk_decode(inputs)
                        self.assertEqual(legacy.call_count, count)
                        decode.assert_not_called()
                        wheel.return_value = False
                        backend.topk_decode(inputs)
                    fused.assert_not_called()
                    self.assertEqual(decode.call_count, count)
                    self.assertEqual(legacy.call_count, count)

    def test_legacy_wheel_and_unsupported_layout_fall_back(self):
        scores = torch.empty((2, 16), dtype=torch.bfloat16)
        pages = torch.zeros((2, 2), dtype=torch.int32)
        output = torch.empty((2, 4), dtype=torch.int32)
        for supported, page_table in (
            (False, pages),
            (True, torch.zeros((2, 4), dtype=torch.int32)[:, ::2]),
        ):
            with self.subTest(supported=supported, page_stride=page_table.stride(1)):
                fused = Mock()
                with (
                    patch.object(deep_select, "_wheel_available", return_value=True),
                    patch.object(
                        deep_select,
                        "_wheel_fused_page_transform",
                        return_value=fused if supported else None,
                    ),
                    patch.object(
                        deep_select, "_wheel_page_transform", return_value=output
                    ) as legacy,
                ):
                    result = deep_select.topk_page_transform(
                        scores,
                        4,
                        page_table=page_table,
                        page_size=8,
                        output_idx=output,
                    )
                self.assertIs(result, output)
                legacy.assert_called_once()
                fused.assert_not_called()

    def test_sparse_dispatch_uses_fused_api_and_retains_previous_fallback(self):
        scores = torch.empty((2, 16), dtype=torch.bfloat16)
        lengths = torch.tensor([3, 16], dtype=torch.int32)
        blocks = torch.tensor([[7, 1], [6, 2]], dtype=torch.int32)
        output = torch.empty((2, 4), dtype=torch.int32)
        fused = Mock(return_value=output)
        with (
            patch.object(deep_select, "_wheel_available", return_value=True) as wheel,
            patch.object(
                deep_select, "_wheel_fused_page_transform", return_value=fused
            ) as native,
            patch.object(deep_select, "_wheel_scores", side_effect=lambda x: x),
            patch.object(deep_select, "_wheel_page_transform") as legacy,
            patch.object(sparse_table, "is_sail", return_value=True),
            patch.object(sparse_table, "topk_transform_sparse_bf16_v2") as v2,
            patch.object(sparse_table, "topk_transform_sparse") as small,
        ):
            sparse_table._run_sparse_topk(scores, lengths, blocks, output)
            self.assertEqual(fused.call_args.kwargs["page_size"], 8)
            self.assertIs(fused.call_args.kwargs["output_idx"], output)
            v2.assert_not_called()
            small.assert_not_called()
            native.return_value = None
            with envs.SGLANG_OPT_DSV41_TOPK_V2.override(True):
                sparse_table._run_sparse_topk(scores, lengths, blocks, output)
                legacy.assert_called_once()
                v2.assert_not_called()
                wheel.return_value = False
                sparse_table._run_sparse_topk(scores, lengths, blocks, output)
            with envs.SGLANG_OPT_DSV41_TOPK_V2.override(False):
                sparse_table._run_sparse_topk(scores, lengths, blocks, output)
            v2.assert_called_once_with(scores, lengths, blocks, output)
            small.assert_called_once_with(scores, lengths, blocks, output)

    def test_ragged_prefill_preserves_wheel_and_offsets(self):
        scores = torch.empty((2, 16), dtype=torch.bfloat16)
        lens = torch.tensor([4, 16], dtype=torch.int32)
        offsets = torch.tensor([4, 20], dtype=torch.int32)
        out = torch.empty((2, 4), dtype=torch.int32)
        with (
            patch.object(scoring, "is_sail", return_value=True),
            envs.SGLANG_OPT_DSV41_TOPK_V2.override(True),
            patch.object(deep_select, "_wheel_available", return_value=True),
            patch.object(deep_select, "_wheel_topk") as wheel,
            patch.object(scoring, "topk_transform_ragged_v2") as v2,
        ):
            scoring.topk_ragged(scores, lens, out=out, offsets=offsets)
        v2.assert_not_called()
        self.assertIs(wheel.call_args.kwargs["output_idx_offset"], offsets)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a PPU")
    @torch.inference_mode()
    def test_captured_sparse_prefill_writes_both_views_from_one_selection(self):
        if not deep_select._wheel_available():
            self.skipTest("requires the optional PPU DeepSelect wheel")
        rows, width, k, page_size = 6, 2048, 512, 8
        scores = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
        lengths = torch.tensor(
            [0, 1, 511, 512, 1024, 2048], dtype=torch.int32, device="cuda"
        )
        cols = torch.arange(width // page_size, dtype=torch.int32, device="cuda")
        owner = torch.arange(rows, dtype=torch.int32, device="cuda").unsqueeze(1)
        logical_base = (1 + owner) * 512
        blocks = logical_base + cols
        phys_blocks = logical_base * 2 + cols.flip(0)
        raw, pages = [
            torch.empty((rows, k + 3), dtype=torch.int32, device="cuda")[:, 1 : k + 1]
            for _ in range(2)
        ]

        def run():
            assert sparse_table._try_captured_sparse_topk(
                scores, lengths, blocks, phys_blocks, raw, pages
            )

        def check():
            valid = raw >= 0
            self.assertTrue(bool((raw[~valid] == -1).all()))
            torch.testing.assert_close(
                valid.sum(dim=1).int(), lengths.clamp_max(k), rtol=0, atol=0
            )
            compact = (raw // page_size - logical_base) * page_size + raw % page_size
            self.assertTrue(
                bool((~valid | ((compact >= 0) & (compact < lengths[:, None]))).all())
            )
            safe = compact.long().clamp_min(0)
            expected = (
                phys_blocks.gather(1, safe // page_size) * page_size + safe % page_size
            )
            expected = torch.where(valid, expected, -1).int()
            torch.testing.assert_close(pages, expected, rtol=0, atol=0)
            selected = scores.gather(1, safe).masked_fill(~valid, -torch.inf)
            rankable = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
            baseline = scores.masked_fill(~rankable, -torch.inf).topk(k, dim=1).values
            torch.testing.assert_close(
                selected.sort(dim=1).values, baseline.sort(dim=1).values, rtol=0, atol=0
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        check()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for _ in range(2):
            scores.copy_(scores.roll(1, 0))
            lengths.copy_(lengths.roll(1, 0))
            phys_blocks.add_(256)
            raw.fill_(-42)
            pages.fill_(-42)
            graph.replay()
            torch.cuda.synchronize()
            check()


if __name__ == "__main__":
    unittest.main()

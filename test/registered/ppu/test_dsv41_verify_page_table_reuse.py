"""Verify page-table load reuse with fresh row owners on each replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    build_page_table_positions_small,
)
from sglang.srt.layers.attention import deepseek_v4_backend as dsv4_backend
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestDSV41VerifyPageTableReuse(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not is_sail_runtime():
            self.skipTest("Requires PPU")

    def test_changed_owners_and_physical_pages(self):
        for requests, page_size, pages in (
            (64, 32, 4104),
            (8, 64, 2052),
            (8, 256, 2052),
            (32, 256, 4104),
            (64, 256, 4104),
        ):
            with self.subTest(requests=requests, page_size=page_size):
                rows = requests * 4
                rows_ids = torch.arange(rows, device="cuda", dtype=torch.int64)
                arena = torch.empty(
                    (requests + 7, pages * page_size + 32),
                    dtype=torch.int32,
                    device="cuda",
                )
                physical = arena[:, : pages * page_size : page_size]
                lengths = torch.empty((rows,), dtype=torch.int32, device="cuda")
                owners = torch.empty_like(rows_ids)

                def update(step):
                    if step == 0:
                        lookup = rows_ids // 4
                    elif step == 1:
                        lookup = torch.where(
                            rows_ids % 7 == 3, rows_ids * 5, rows_ids // 4
                        )
                    else:
                        lookup = rows_ids
                    owners.copy_((lookup * 11 + step) % (requests + 7))
                    physical.random_(-2 * page_size, 50000)
                    lengths.copy_((rows_ids + step * 67) % 513)

                def run(reuse):
                    return build_page_table_positions_small(
                        req_to_token=arena,
                        req_pool_indices_repeated=owners,
                        seq_lens_casual=lengths,
                        max_seq_len=pages * page_size - 3,
                        page_size=page_size,
                        swa_window=128,
                        reuse_request_pages=reuse,
                        write_c1_indexer_pages=reuse and page_size == 256,
                    )

                update(0)
                run(True)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = run(True)
                for step in (0, 1, 2, 0):
                    update(step)
                    graph.replay()
                    expected = run(False)
                    for field in (
                        "seq_lens_casual",
                        "positions_casual",
                        "page_table",
                        "swa_topk_lengths",
                    ):
                        self.assertTrue(
                            torch.equal(
                                getattr(result, field), getattr(expected, field)
                            ),
                            (step, field),
                        )
                    if page_size == 256:
                        index = expand_index_page_table(
                            expected.page_table,
                            full_page_size=256,
                            compress_ratio=1,
                            index_page_size=128,
                        )
                        self.assertTrue(torch.equal(result.indexer_page_table, index))
                    else:
                        self.assertIsNone(result.indexer_page_table)
                    self.assertIsNone(expected.indexer_page_table)

    def test_only_c1_consumes_prebuilt_table(self):
        full = torch.tensor([[5, 3]], dtype=torch.int32, device="cuda")
        expanded = torch.tensor([[10, 11, 6, 7]], dtype=torch.int32, device="cuda")
        lengths = torch.tensor([1], dtype=torch.int32, device="cuda")
        core = SimpleNamespace(
            page_table=full, c1_topk_lengths_clamp1=lengths, c2_topk_lengths_raw=lengths
        )
        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(get_index_k_page_size=lambda _: 128),
            page_size=256,
            index_head_dim=128,
            index_n_heads=32,
            dsa_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False),
            enable_deepseek_v4_fp4_indexer=False,
        )

        init = dsv4_backend.DeepseekV4AttnBackend.init_forward_metadata_indexer
        with (
            patch.object(dsv4_backend, "PagedIndexerMetadata", side_effect=dict),
            patch.object(
                dsv4_backend, "expand_index_page_table", wraps=expand_index_page_table
            ) as expand,
        ):
            c1 = init(backend, core, compress_ratio=1, prebuilt_c1_page_table=expanded)
            expand.assert_not_called()
            c2 = init(backend, core, compress_ratio=2, prebuilt_c1_page_table=expanded)
            expand.assert_called_once()
        self.assertIs(c1["page_table"], expanded)
        self.assertIs(c2["page_table"], full)

    def test_uniform_verify_passes_only_c1_prebuilt_pages(self):
        kw = dict(dtype=torch.int32, device="cuda")
        lens = torch.full((8,), 32, **kw)
        reqs = torch.arange(8, **kw)
        built = SimpleNamespace(indexer_page_table=torch.empty((32, 4), **kw))
        core = SimpleNamespace(low_ratios=(1, 2))
        backend = SimpleNamespace(
            speculative_num_draft_tokens=4,
            _uses_small_attn_metadata=lambda *_: True,
            has_c4=False,
            has_c128=False,
            req_to_token=torch.empty((8, 512), **kw),
            MAX_SEQ_LEN_FOR_CAPTURE=512,
            page_size=256,
            token_to_kv_pool=SimpleNamespace(get_index_k_page_size=lambda _: 128),
            expand_extend_with_same_length=lambda **_: (
                lens.repeat_interleave(4),
                reqs.repeat_interleave(4),
            ),
            _expand_prefill_casually_vectorized=lambda **_: (
                lens.repeat_interleave(4),
                reqs.repeat_interleave(4),
            ),
            make_core_attn_metadata=Mock(return_value=core),
            init_forward_metadata_indexer=Mock(return_value=None),
        )
        build = dsv4_backend.DeepseekV4AttnBackend.make_forward_metadata_from_raw_verify
        for ragged, padded in ((False, False), (True, False), (False, True)):
            with self.subTest(ragged=ragged, padded=padded):
                raw = SimpleNamespace(
                    req_pool_indices=reqs,
                    seq_lens=lens,
                    out_cache_loc=torch.empty((33 if padded else 32,), **kw),
                    extend_seq_lens=torch.full((8,), 4, **kw),
                    extend_start_loc=reqs * 4,
                    verify_lens=lens if ragged else None,
                    total_verify_tokens=32,
                    c128_compress_metadata=None,
                )
                backend.init_forward_metadata_indexer.reset_mock()
                with patch(
                    "sglang.kernels.ops.attention.dsv4.attn_metadata_kernels"
                    ".build_page_table_positions_small",
                    return_value=built,
                ) as page_builder:
                    build(backend, raw)
                if ragged or padded:
                    page_builder.assert_not_called()
                    expected = None
                else:
                    self.assertTrue(
                        page_builder.call_args.kwargs["write_c1_indexer_pages"]
                    )
                    expected = built
                self.assertIs(
                    backend.make_core_attn_metadata.call_args.kwargs["page_table_prep"],
                    expected,
                )
                c1, c2 = backend.init_forward_metadata_indexer.call_args_list
                self.assertIs(
                    c1.kwargs["prebuilt_c1_page_table"],
                    None if expected is None else expected.indexer_page_table,
                )
                self.assertNotIn("prebuilt_c1_page_table", c2.kwargs)


if __name__ == "__main__":
    unittest.main()

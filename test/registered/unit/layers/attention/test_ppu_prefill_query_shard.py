"""CPU coverage of rank-local paged Top-K query sharding."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops.attention.dsa import ppu_prefill_topk_map
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _IndexedCpuTensor(torch.Tensor):
    """Give CPU test operands the device ordinal expected by the indexer."""

    @property
    def device(self):
        return torch.device("cpu:0")


class TestPpuPrefillQueryShard(CustomTestCase):
    def test_eligibility_guards(self):
        indexer = SimpleNamespace(
            use_fp4=True, index_topk=2048, dsa_enable_prefill_cp=False
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, ppu_prefill_topk_pure_extend=True
        )
        attention = SimpleNamespace(page_table_1=object(), topk_indices_offset=None)
        backend = SimpleNamespace(is_sgl_kernel=lambda: True)
        metadata = SimpleNamespace(
            topk_transform_method=TopkTransformMethod.PAGED,
            attn_metadata=attention,
            topk_backend=backend,
            force_unfused_topk=False,
        )
        parallel = SimpleNamespace(attn_tp_size=2, attn_cp_size=1)

        def eligible(rows=2048):
            return dsa_indexer.Indexer._use_ppu_prefill_query_shard(
                indexer, batch, metadata, rows
            )

        with (
            envs.SGLANG_ENABLE_DSA_PPU_PREFILL_QUERY_SHARD.override(True),
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_DSA_TOPK_BROADCAST.override(False),
            patch.multiple(
                dsa_indexer,
                is_sail=lambda: True,
                is_cp_active=lambda batch: False,
                dsa_shards_index_k=lambda: False,
                _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
                get_parallel=lambda: parallel,
            ),
        ):
            self.assertTrue(eligible())
            self.assertFalse(eligible(2047))
            cases = (
                (indexer, "use_fp4", False),
                (indexer, "index_topk", 1024),
                (indexer, "dsa_enable_prefill_cp", True),
                (batch, "forward_mode", ForwardMode.DECODE),
                (batch, "ppu_prefill_topk_pure_extend", False),
                (metadata, "topk_transform_method", TopkTransformMethod.RAGGED),
                (metadata, "force_unfused_topk", True),
                (attention, "page_table_1", None),
                (attention, "topk_indices_offset", object()),
                (backend, "is_sgl_kernel", lambda: False),
                (parallel, "attn_tp_size", 1),
                (parallel, "attn_cp_size", 2),
            )
            for target, name, value in cases:
                with (
                    self.subTest(name=name, value=value),
                    patch.object(target, name, value),
                ):
                    self.assertFalse(eligible())
            with envs.SGLANG_ENABLE_DSA_PPU_PREFILL_QUERY_SHARD.override(False):
                self.assertFalse(eligible())
            with envs.SGLANG_DSA_TOPK_BROADCAST.override(True):
                self.assertFalse(eligible())
            with patch.object(
                dsa_indexer,
                "_is_in_piecewise_or_breakable_cuda_graph",
                return_value=True,
            ):
                self.assertFalse(eligible())

    def test_chunked_unequal_shards_map_each_ranks_pages(self):
        # Two requests have cached prefixes of different sizes and unequal
        # extend lengths. Score rows are split by the actual TP balancing logic.
        extends = [2045, 2052]
        sequence_lengths = [3000, 3400]
        rows = sum(extends)
        width = max(sequence_lengths)
        owners = torch.repeat_interleave(torch.arange(2), torch.tensor(extends))
        row_lengths = torch.cat(
            [
                torch.arange(seq - ext + 1, seq + 1, dtype=torch.int32)
                for seq, ext in zip(sequence_lengths, extends)
            ]
        )
        ks = torch.cat(
            [
                torch.full((extends[0],), 0),
                torch.full((extends[1],), sequence_lengths[0]),
            ]
        ).to(torch.int32)
        ke = ks + row_lengths
        bounds = dsa_indexer.Indexer._indexer_tp_split_bounds(
            torch.tensor(sequence_lengths), extends, rows, 2
        )
        sizes = [bounds[1], rows - bounds[1]]
        self.assertNotEqual(sizes[0], sizes[1])

        def raw_indices(row_ids, lengths):
            offsets = torch.arange(4, dtype=torch.int64)
            raw = (row_ids[:, None] * 13 + offsets * 17) % lengths[:, None]
            raw[:, -1] = -1
            return raw.to(torch.int32)

        expected_raw = raw_indices(torch.arange(rows), row_lengths)

        def map_reference(raw, row_owners, pages):
            mapped = pages[row_owners.long()[:, None], raw.clamp_min(0).long()]
            return mapped.masked_fill(raw < 0, -1)

        q = torch.arange(rows, dtype=torch.int32).reshape(rows, 1, 1)
        q = q.as_subclass(_IndexedCpuTensor)
        q_fp4 = (q, torch.zeros((rows, 1), dtype=torch.int32))
        weights = torch.ones((rows, 1, 1), dtype=torch.float32)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens_cpu=torch.tensor(sequence_lengths),
            extend_seq_lens_cpu=extends,
        )
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_scale_buffer=lambda *args: (
                torch.zeros((sum(sequence_lengths), 1), dtype=torch.uint8),
                torch.zeros((sum(sequence_lengths), 4), dtype=torch.uint8),
            ),
        )

        for rank in range(2):
            pages = torch.stack(
                [
                    torch.arange(width, dtype=torch.int32)
                    + rank * 100000
                    + request * 10000
                    for request in range(2)
                ]
            )
            expected = map_reference(expected_raw, owners, pages)
            chunk_sizes = []
            mapper_hits = []

            def scores(query, kv, weights, start, end, *, chunks=chunk_sizes, **kwargs):
                row_ids = query[0][:, 0, 0].as_subclass(torch.Tensor)
                chunks.append(len(row_ids))
                return row_ids.to(torch.float32)[:, None].expand(-1, width)

            def select(logits, lengths, topk):
                self.assertEqual(topk, 4)
                return raw_indices(logits[:, 0].to(torch.int64), lengths)

            def transform(
                logits, topk, *, ke_offset, batch_idx_list, table=pages, **kwargs
            ):
                return map_reference(
                    select(logits, ke_offset, topk), batch_idx_list, table
                )

            def gather(local, *, sizes, output, current_rank=rank):
                self.assertEqual(sizes, [bounds[1], rows - bounds[1]])
                self.assertTrue(
                    torch.equal(
                        local,
                        expected_raw[bounds[current_rank] : bounds[current_rank + 1]],
                    )
                )
                output.copy_(expected_raw)

            group = SimpleNamespace(
                world_size=2,
                rank_in_group=rank,
                pynccl_comm=SimpleNamespace(available=True),
                all_gatherv=gather,
            )
            attention = SimpleNamespace(page_table_1=pages, topk_indices_offset=None)
            metadata = SimpleNamespace(
                get_logical_page_table=lambda: [0, 1],
                get_indexer_kvcache_range=lambda: (ks, ke),
                get_indexer_seq_len_cpu=lambda: torch.tensor(sequence_lengths),
                get_indexer_seq_len=lambda: torch.tensor(sequence_lengths),
                get_seqlens_expanded=lambda: row_lengths,
                get_token_to_batch_idx=lambda: owners,
                topk_backend=SimpleNamespace(topk_func=select),
                topk_transform=transform,
                attn_metadata=attention,
                force_unfused_topk=False,
            )
            indexer = SimpleNamespace(
                use_fp4=True,
                bf16_indexer=False,
                index_topk=4,
                dsa_enable_prefill_cp=False,
                tp_split_min_rows=None,
                _indexer_tp_split_bounds=dsa_indexer.Indexer._indexer_tp_split_bounds,
                _get_mqa_logits_budget_bytes=lambda device: width * 6 * 257,
                _with_real_sm_count=nullcontext,
                _pad_heads_for_deep_gemm=lambda query, weight: (query, weight, 1),
                _get_mqa_logits_dispatch=scores,
                _mask_init_and_local_tokens=lambda *args: None,
            )
            indexer._indexer_tp_split = lambda indexer=indexer, **kwargs: (
                dsa_indexer.Indexer._indexer_tp_split(indexer, **kwargs)
            )

            def map_kernel(raw, row_owners, page_table, output, hits=mapper_hits):
                hits.append(True)
                output.copy_(map_reference(raw, row_owners, page_table))
                return True

            with (
                patch.multiple(
                    dsa_indexer,
                    _is_cuda=True,
                    _is_hip=False,
                    _is_xpu=False,
                    _enable_logits_nan_check=False,
                    is_sail=lambda: True,
                    is_cp_active=lambda batch: False,
                    dsa_shards_index_k=lambda: False,
                    get_is_capture_mode=lambda: False,
                    get_token_to_kv_pool=lambda: pool,
                    get_parallel=lambda group=group: SimpleNamespace(
                        attn_tp_group=group
                    ),
                    mqa_logits_row_bytes=lambda value: value * 4,
                    mqa_logits_should_chunk=lambda **kwargs: (True, width * 6 * 257),
                ),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                patch.object(
                    ppu_prefill_topk_map, "try_map_raw", side_effect=map_kernel
                ),
            ):
                # Compare the split paths against the actual replicated indexer path.
                for sharded, kernel in ((False, False), (True, False), (True, True)):
                    with self.subTest(rank=rank, sharded=sharded, kernel=kernel):
                        indexer._use_ppu_prefill_query_shard = (
                            lambda *args, enabled=sharded: enabled
                        )
                        mapper_hits.clear()
                        chunk_sizes.clear()
                        output = torch.full((rows, 4), -1, dtype=torch.int32)
                        with envs.SGLANG_ENABLE_DSA_PPU_PREFILL_TOPK_MAP.override(
                            kernel
                        ):
                            actual = dsa_indexer.Indexer._get_topk_ragged(
                                indexer,
                                False,
                                batch,
                                0,
                                q_fp4,
                                weights,
                                metadata,
                                output,
                            )
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertGreater(len(chunk_sizes), 1)
                        self.assertEqual(bool(mapper_hits), kernel)

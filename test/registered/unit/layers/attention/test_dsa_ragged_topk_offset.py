"""CPU regression for CP ragged TopK offset ordering before row padding."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import dsa_backend as dsa_backend_mod
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSARaggedTopkOffset(CustomTestCase):
    def test_ragged_offsets_apply_before_padding(self):
        class AfterRagged(Exception):
            pass

        def make_backend(captured):
            backend = SimpleNamespace(
                kv_layers=SimpleNamespace(
                    read=lambda layer_id: SimpleNamespace(
                        key=lambda: torch.zeros((4, 1, 8))
                    )
                ),
                dsa_shards_index_k=False,
                use_fused_topk=False,
                hisparse_coordinator=None,
                get_topk_transform_method=lambda mode: TopkTransformMethod.RAGGED,
                dsa_prefill_impl="flashmla_sparse",
                dsa_decode_impl="flashmla_kv",
                use_mha=False,
                forward_metadata=None,
                _resolve_kpool_tail_backend=lambda topk, impl: impl,
                _check_kpool_tail_backend=lambda topk, impl, phase: None,
            )

            def capture_pad(topk_indices, target_rows):
                padded = dsa_backend_mod.DeepseekSparseAttnBackend._pad_topk_indices(
                    backend, topk_indices, target_rows
                )
                captured["topk"] = padded
                raise AfterRagged

            backend._pad_topk_indices = capture_pad
            return backend

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=1,
            v_head_dim=4,
            head_dim=8,
            is_cross_attention=False,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)

        for rows, offsets, expected in (
            (
                2,
                torch.tensor([10, 20], dtype=torch.int32),
                torch.tensor(
                    [[10, -1], [21, 22], [-1, -1], [-1, -1]], dtype=torch.int32
                ),
            ),
            (
                3,
                torch.tensor([[10], [20]], dtype=torch.int32),
                torch.tensor(
                    [[10, -1], [21, 22], [-1, -1], [-1, -1]], dtype=torch.int32
                ),
            ),
            (
                0,
                torch.empty((0,), dtype=torch.int32),
                torch.full((4, 2), -1, dtype=torch.int32),
            ),
        ):
            with self.subTest(rows=rows, ndim=offsets.ndim):
                captured = {}
                backend = make_backend(captured)
                backend.forward_metadata = SimpleNamespace(topk_indices_offset=offsets)
                topk = torch.tensor([[0, -1], [1, 2], [900, 901]], dtype=torch.int32)[
                    :rows
                ]
                q = torch.zeros((4, 1, 8), dtype=torch.bfloat16)
                with self.assertRaises(AfterRagged):
                    dsa_backend_mod.DeepseekSparseAttnBackend.forward_extend(
                        backend,
                        q,
                        None,
                        None,
                        layer,
                        batch,
                        save_kv_cache=False,
                        topk_indices=topk,
                    )
                torch.testing.assert_close(captured["topk"], expected)

    def test_cp_no_prefix_ragged_offsets_align_with_full_gathered_kv(self):
        """When CP drops a request with 0 local rows on a no-prefix batch,
        ragged offsets must index the full gathered KV, not compacted cu_seqlens_k."""

        def run_init(extend_prefix_lens_cpu):
            req_to_token = torch.arange(16, dtype=torch.int32).reshape(2, 8)
            backend = SimpleNamespace(
                speculative_num_draft_tokens=0,
                req_to_token=req_to_token,
                req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
                _gather_token_table=lambda table, idx, width: table[idx, :width],
                runner_ids=None,
                _kv_shard_pool=None,
                set_dsa_prefill_impl=lambda fb: None,
                dsa_decode_impl="flashmla_kv",
                dsa_prefill_impl="flashmla_sparse",
                use_mha=False,
                get_topk_transform_method=lambda mode: TopkTransformMethod.RAGGED,
                dsa_index_kpool=1,
                physical_page_size=64,
                real_page_span=64,
                token_to_kv_pool=SimpleNamespace(
                    dtype=torch.bfloat16, size=1024, page_size=64
                ),
                dsa_shards_index_k=False,
                dsa_index_topk=2,
                device=torch.device("cpu"),
                attn_dcp_size=1,
                _transform_table_1_to_real=lambda pt: pt,
                _cal_indexer_k_start_end=lambda fb, bs_idx_cpu: (None, None),
                get_device_int32_arange=lambda n: torch.arange(n, dtype=torch.int32),
                _build_topk_v2_plan=lambda seqlens: None,
                _dcp_topk_length_buffer=lambda mode, seqlens: None,
                _init_kpool_metadata=lambda metadata, *a, **kw: metadata,
                init_kernel_metadata=lambda fb: None,
            )

            # CP2 rank 1 on lengths [1, 4]: drops request 0 (bs_idx=[1]) and keeps
            # 2 local query rows from request 1 (plus 1 CP padding row in q_nope).
            fake_strategy = SimpleNamespace(
                shard_local_tokens=lambda t: t[1::2],
                shard_per_request=lambda ext_cpu, ext_t: (
                    [2],
                    torch.tensor([2], dtype=torch.int32),
                    [1],
                    torch.tensor([1], dtype=torch.int64),
                ),
            )
            seq_lens_list = [
                1 + extend_prefix_lens_cpu[0],
                4 + extend_prefix_lens_cpu[1],
            ]
            forward_batch = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.EXTEND,
                seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32),
                seq_lens_cpu=torch.tensor(seq_lens_list, dtype=torch.int32),
                seq_lens_sum=sum(seq_lens_list),
                extend_seq_lens_cpu=[1, 4],
                extend_seq_lens=torch.tensor([1, 4], dtype=torch.int32),
                extend_prefix_lens_cpu=extend_prefix_lens_cpu,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            )

            with (
                patch.object(
                    dsa_backend_mod,
                    "can_dsa_prefill_cp_interleave",
                    return_value=True,
                ),
                patch.object(
                    dsa_backend_mod, "get_cp_strategy", return_value=fake_strategy
                ),
                patch.object(
                    dsa_backend_mod,
                    "compute_cu_seqlens",
                    side_effect=lambda lens: torch.cat(
                        (
                            torch.zeros(1, dtype=torch.int32),
                            lens.to(torch.int32).cumsum(0, dtype=torch.int32),
                        )
                    ),
                ),
                patch.object(
                    dsa_backend_mod,
                    "compute_dsa_seqlens",
                    side_effect=lambda original_seq_lens, **kw: original_seq_lens,
                ),
                patch.object(
                    dsa_backend_mod,
                    "pad_dsa_cache_seqlens",
                    side_effect=lambda fb, lens: lens,
                ),
                patch.object(dsa_backend_mod, "is_cuda", return_value=False),
            ):
                dsa_backend_mod.DeepseekSparseAttnBackend.init_forward_metadata(
                    backend, forward_batch
                )
            return backend.forward_metadata

        # No-prefix CP2 [1, 4] on rank 1: full gathered KV starts req 1 at offset 1.
        no_prefix_meta = run_init([0, 0])
        torch.testing.assert_close(
            no_prefix_meta.topk_indices_offset,
            torch.tensor([1, 1], dtype=torch.int32),
        )

        # Feed that offset into forward_extend with 2 real rows + 1 CP padding row.
        class AfterRagged(Exception):
            pass

        captured = {}
        ext_backend = SimpleNamespace(
            kv_layers=SimpleNamespace(
                read=lambda layer_id: SimpleNamespace(
                    key=lambda: torch.zeros((5, 1, 8))
                )
            ),
            dsa_shards_index_k=False,
            use_fused_topk=False,
            hisparse_coordinator=None,
            get_topk_transform_method=lambda mode: TopkTransformMethod.RAGGED,
            dsa_prefill_impl="flashmla_sparse",
            dsa_decode_impl="flashmla_kv",
            use_mha=False,
            forward_metadata=no_prefix_meta,
            _resolve_kpool_tail_backend=lambda topk, impl: impl,
            _check_kpool_tail_backend=lambda topk, impl, phase: None,
        )

        def capture_pad(topk_indices, target_rows):
            captured["topk"] = (
                dsa_backend_mod.DeepseekSparseAttnBackend._pad_topk_indices(
                    ext_backend, topk_indices, target_rows
                )
            )
            raise AfterRagged

        ext_backend._pad_topk_indices = capture_pad
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=1,
            v_head_dim=4,
            head_dim=8,
            is_cross_attention=False,
        )
        with self.assertRaises(AfterRagged):
            dsa_backend_mod.DeepseekSparseAttnBackend.forward_extend(
                ext_backend,
                torch.zeros((3, 1, 8), dtype=torch.bfloat16),
                None,
                None,
                layer,
                SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                save_kv_cache=False,
                topk_indices=torch.tensor([[0, -1], [1, 2]], dtype=torch.int32),
            )
        torch.testing.assert_close(
            captured["topk"],
            torch.tensor([[1, -1], [2, 3], [-1, -1]], dtype=torch.int32),
        )

        # Prefix-sharing CP2 batch gathers KV via bs_idx-filtered page_table_1_flattened,
        # so compacted cu_seqlens_k[:-1] (offset 0 for the sole selected request) still applies.
        prefix_meta = run_init([1, 0])
        torch.testing.assert_close(
            prefix_meta.topk_indices_offset,
            torch.tensor([0, 0], dtype=torch.int32),
        )


if __name__ == "__main__":
    unittest.main()

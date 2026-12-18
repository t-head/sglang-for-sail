"""CPU regression for CP ragged TopK offset ordering before row padding."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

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
                topk = torch.tensor(
                    [[0, -1], [1, 2], [900, 901]], dtype=torch.int32
                )[:rows]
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


if __name__ == "__main__":
    unittest.main()

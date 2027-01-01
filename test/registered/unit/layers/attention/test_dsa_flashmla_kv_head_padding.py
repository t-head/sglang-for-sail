import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSAFlashMLAKVHeadPadding(CustomTestCase):
    def test_sail_preserves_native_heads(self):
        with patch.object(dsa_backend, "_is_sail", True):
            for heads in (1, 8, 24, 32, 64, 65, 96, 128, 129, 256):
                with self.subTest(heads=heads):
                    self.assertEqual(
                        dsa_backend._flashmla_kv_padded_heads(heads), heads
                    )

    def test_legacy_flashmla_padding(self):
        with (
            patch.object(dsa_backend, "_is_sail", False),
            patch.object(dsa_backend, "_is_cuda", False),
        ):
            for heads, target in (
                (1, 64),
                (24, 64),
                (64, 64),
                (65, 128),
                (96, 128),
                (128, 128),
                (129, 129),
            ):
                with self.subTest(heads=heads):
                    self.assertEqual(
                        dsa_backend._flashmla_kv_padded_heads(heads), target
                    )

    @patch.object(dsa_backend, "_is_sail", True)
    def test_native_q_reconstruction(self):
        backend = dsa_backend.DeepseekSparseAttnBackend.__new__(
            dsa_backend.DeepseekSparseAttnBackend
        )
        backend._flashmla_kv_pad_q_in_place = False
        q = torch.randn(3, 24, 6)
        nope, rope = q.split([4, 2], dim=-1)
        adjacent = backend._flashmla_kv_q(nope, rope)
        self.assertEqual(adjacent.data_ptr(), q.data_ptr())
        torch.testing.assert_close(adjacent, q)
        separate = backend._flashmla_kv_q(nope.contiguous(), rope.contiguous())
        torch.testing.assert_close(separate, q)

    @patch.object(dsa_backend, "_is_sail", True)
    def test_decode_uses_native_heads_for_q_metadata_and_output(self):
        heads, dim, v_dim = 96, 4, 3
        backend = dsa_backend.DeepseekSparseAttnBackend.__new__(
            dsa_backend.DeepseekSparseAttnBackend
        )
        backend.physical_page_size = 64
        backend.kv_cache_dim = dim
        backend.dsa_kv_cache_store_fp8 = True
        backend.dsa_index_kpool = 1
        backend.dsa_index_topk = 2
        backend.flashmla_kv_format = "V32"
        backend.flashmla_kv_num_q_heads = dsa_backend._flashmla_kv_padded_heads(heads)
        lengths = torch.tensor([2, 2], dtype=torch.int32)
        q = torch.randn(2, heads, dim)

        def decode(q, **kwargs):
            self.assertEqual(q.shape, (2, 1, heads, dim))
            return q[..., :v_dim], None

        with (
            patch.object(
                backend, "_call_get_mla_metadata", return_value=(None, None)
            ) as scheduler,
            patch.object(backend, "_call_flash_mla_with_kvcache", side_effect=decode),
        ):
            metadata = backend._compute_flashmla_metadata(lengths, seq_len_q=1)
            output = backend._forward_flashmla_kv(
                q_all=q,
                kv_cache=torch.zeros(64, dim),
                v_head_dim=v_dim,
                sm_scale=1.0,
                layer=SimpleNamespace(tp_q_head_num=heads, head_dim=dim),
                metadata=SimpleNamespace(
                    dsa_cache_seqlens_int32=lengths, flashmla_metadata=metadata
                ),
                page_table_1=torch.zeros(2, 2, dtype=torch.int32),
                forward_batch=SimpleNamespace(),
            )

        self.assertEqual(scheduler.call_args.kwargs["num_heads_q"], heads)
        self.assertEqual(scheduler.call_args.kwargs["num_q_tokens_per_head_k"], heads)
        torch.testing.assert_close(output, q[:, None, :, :v_dim])


if __name__ == "__main__":
    unittest.main()

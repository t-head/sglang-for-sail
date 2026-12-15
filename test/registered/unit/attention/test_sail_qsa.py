"""CPU regression for the SAIL TileLang QSA decode kernel."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qsa import mqa
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSailQSA(CustomTestCase):
    def test_decode_mqa_zero_pads_to_sail_mma_width(self):
        # TileLang rejects the eight-head CUDA layout on SAIL. The extra heads
        # must not contribute to the indexer's sum over heads.
        q = torch.ones(2, 4, 128, dtype=torch.bfloat16)
        k = torch.ones(2, 16, 1, 128, dtype=q.dtype)
        pages = torch.tensor([[0], [1]], dtype=torch.int32)
        lengths = torch.tensor([8, 12], dtype=torch.int32)

        def kernel(query, cache, table, lens, logits, scale):
            self.assertEqual(query.shape, (2, 1, 16, 128))
            logits.copy_(
                mqa.torch_qsa_mqa_decode(query[:, 0], cache, table, lens, 16, scale)
            )

        with (
            patch.object(mqa, "is_sail", return_value=True),
            patch.object(mqa, "is_hip", return_value=False),
            patch.object(mqa, "HAS_TILELANG", True),
            patch.object(mqa, "_decode_ctas_per_row", return_value=1),
            patch.object(
                mqa, "_tilelang_qsa_mqa_decode_kernel", return_value=kernel, create=True
            ),
        ):
            actual = mqa.tilelang_qsa_mqa_decode(q, k, pages, lengths, 16, 1.0)
        expected = mqa.torch_qsa_mqa_decode(q, k, pages, lengths, 16, 1.0)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()

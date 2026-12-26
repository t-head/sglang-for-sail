"""CPU unit tests for DSA TopK V2 zero-copy ragged selection on compressed logits."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDSATopkV2ZeroCopy(CustomTestCase):
    def _meta(self, **overrides):
        base = dict(
            force_unfused_topk=False,
            topk_transform_method=TopkTransformMethod.RAGGED,
            topk_backend=DSATopKBackend.SGL_KERNEL,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_full_and_chunked_predicates(self):
        offset = torch.zeros(4, dtype=torch.int32)
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
        ):
            self.assertTrue(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                )
            )
            self.assertTrue(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                    topk_offset_override=offset,
                    batch_idx_list=None,
                    require_offset_override=True,
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=False,
                    metadata=self._meta(),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(force_unfused_topk=True),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(topk_transform_method=TopkTransformMethod.PAGED),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(topk_backend=DSATopKBackend.FLASHINFER),
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                    topk_offset_override=None,
                    batch_idx_list=None,
                    require_offset_override=True,
                )
            )
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                    topk_offset_override=offset,
                    batch_idx_list=[0, 1],
                    require_offset_override=True,
                )
            )

        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
        ):
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                )
            )

        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
            envs.SGLANG_DSA_FUSE_TOPK.override(False),
        ):
            self.assertFalse(
                Indexer._can_use_zero_copy_v2_ragged_topk(
                    compressed_logits=True,
                    metadata=self._meta(),
                )
            )


if __name__ == "__main__":
    unittest.main()

"""Ensure Draft weight updates invalidate projections held by replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.models import deepseek_v4_dspark as ds
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSparkMarkovCacheReload(CustomTestCase):
    def test_post_load_clears_cache_in_place(self):
        cache = Mock()
        stage = Mock()
        model = SimpleNamespace(
            markov_head=SimpleNamespace(_draft_w2_cache=cache), stages=[stage]
        )

        ds.DeepseekV4ForCausalLMDSpark.post_load_weights(model)

        cache.reset.assert_called_once_with()
        stage.refresh_mhc_norm_weight_cache.assert_called_once_with()
        self.assertIs(model.markov_head._draft_w2_cache, cache)

    def test_direct_update_guard_depends_on_configuration(self):
        guard = ds.DeepseekV4ForCausalLMDSpark._direct_weight_update_error.fget
        ordinary = ds.envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_CACHE
        compact = ds.envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_COMPACT_CACHE
        model = SimpleNamespace(_opt_markov_w2_tp_shard=True)
        for sail, ordinary_on, compact_on, expected in (
            (True, False, False, False),
            (True, True, False, True),
            (True, False, True, True),
            (False, True, True, False),
        ):
            with (
                self.subTest(sail=sail, ordinary=ordinary_on, compact=compact_on),
                patch.object(ds, "_is_sail", sail),
                ordinary.override(ordinary_on),
                compact.override(compact_on),
            ):
                if expected:
                    self.assertIn("invalidate cached W2", guard(model))
                else:
                    self.assertIsNone(guard(model))


if __name__ == "__main__":
    unittest.main()

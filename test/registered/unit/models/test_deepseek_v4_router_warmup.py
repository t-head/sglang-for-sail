"""CPU checks for the PPU Router's fixed-chunk eager warmup domain."""

import unittest

from sglang.srt.models.deepseek_v4_router_warmup import router_prefill_rows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def plan(chunk_size=33, **overrides):
    kwargs = dict(
        cp_size=4,
        interleave=True,
        attn_tp=1,
        attn_dp=1,
        tp=4,
        ep=4,
        page_size=64,
        moe_backend="megamoe",
    )
    kwargs.update(overrides)
    return router_prefill_rows(chunk_size, **kwargs)


class TestRouterPrefillRows(CustomTestCase):
    def test_interleave_uses_physical_extent_and_gather(self):
        self.assertEqual(list(plan(32)), [4, 8])
        self.assertEqual(list(plan(33)), [4, 8, 12])
        self.assertEqual(list(plan(33, moe_backend="none")), [16, 32, 48])

    def test_megamoe_dp_covers_each_eager_rank_row_count(self):
        self.assertEqual(
            plan(128, cp_size=1, interleave=False, attn_dp=4), range(1, 129)
        )

    def test_unsupported_topologies_and_limits_do_not_warm(self):
        cases = (
            (None, {}),
            (-1, {}),
            (3, {}),
            (128, {"interleave": False}),
            (128, {"moe_backend": "ascend_ops"}),
            (128, {"cp_size": 1, "attn_dp": 4, "moe_backend": "none"}),
            (128, {"cp_size": 1, "attn_dp": 4, "ep": 2}),
            (127, {"cp_size": 1, "attn_dp": 4}),
            (1 << 20, {"cp_size": 7, "moe_backend": "none"}),
        )
        for chunk, overrides in cases:
            with self.subTest(chunk=chunk, overrides=overrides):
                self.assertFalse(plan(chunk, **overrides))


if __name__ == "__main__":
    unittest.main()

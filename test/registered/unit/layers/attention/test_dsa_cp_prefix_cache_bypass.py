"""PD + prefill-CP must bypass the legacy radix prefix cache by configuration.

Pins the SAIL DSA prefix-cache bypass gate: a PD worker that configures
prefill CP always bypasses radix prefix reuse (CP-aware KV resharding
cannot serve radix hits), while the flag alone on a non-PD worker, or a
CP topology without the flag, keeps prefix reuse available.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _bypass_supported(
    *, disaggregation_mode: str, enable_prefill_cp: bool, attn_cp_size: int = 1
):
    from sglang.srt.hardware_backend.sail.attention import dsa_cp_prefix_cache_supported

    with (
        patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=disaggregation_mode),
        ),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(
                enable_prefill_cp=enable_prefill_cp, attn_cp_size=attn_cp_size
            ),
        ),
    ):
        return dsa_cp_prefix_cache_supported()


class TestDsaCpPrefixCacheBypass(CustomTestCase):
    def test_pd_with_prefill_cp_bypasses_prefix_cache(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                self.assertFalse(
                    _bypass_supported(
                        disaggregation_mode=mode, enable_prefill_cp=True
                    )
                )

    def test_pd_without_prefill_cp_keeps_prefix_cache(self):
        # The resolved CP width alone must not decide the gate: an
        # attn_cp_size topology without the explicit flag keeps prefix reuse.
        self.assertTrue(
            _bypass_supported(
                disaggregation_mode="prefill",
                enable_prefill_cp=False,
                attn_cp_size=8,
            )
        )

    def test_standalone_prefill_cp_keeps_prefix_cache(self):
        self.assertTrue(
            _bypass_supported(
                disaggregation_mode="null", enable_prefill_cp=True, attn_cp_size=8
            )
        )


if __name__ == "__main__":
    unittest.main()

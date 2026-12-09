"""GSM8K on the M890 Kimi-K3.1 DCP8/DP4/EP32 MegaMoE serving recipe.

Start the multi-node service with shared-expert attention TP enabled, then run
this file with SGLANG_TEST_KIMI_BASE_URL and SGLANG_TEST_KIMI_GSM8K_THRESHOLD.
"""

import os
import unittest

import requests

from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.test_utils import CustomTestCase


class TestSailKimiK31MegaMoE(CustomTestCase, GSM8KMixin):
    model = "Kimi-K3.1"
    gsm8k_backend = "sgl_eval"
    gsm8k_num_examples = 200
    gsm8k_num_threads = 64

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.base_url = os.environ["SGLANG_TEST_KIMI_BASE_URL"].rstrip("/")
        cls.gsm8k_score_threshold = float(
            os.environ["SGLANG_TEST_KIMI_GSM8K_THRESHOLD"]
        )
        response = requests.get(f"{cls.base_url}/server_info", timeout=30)
        response.raise_for_status()
        config = response.json()
        expected = {
            "moe_a2a_backend": "megamoe",
            "enable_shared_experts_attn_tp": True,
            "dcp_size": 8,
            "ep_size": 32,
        }
        for field, value in expected.items():
            if config.get(field) != value:
                raise ValueError(f"{field} must be {value!r} for this test")


if __name__ == "__main__":
    unittest.main()

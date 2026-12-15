# SPDX-License-Identifier: Apache-2.0
"""Manual 8-GPU SAIL (PPU) DeepSeek-V4.1-Flash E2E sanity test."""

from __future__ import annotations

import os
import unittest

import requests
import torch

from sglang.srt.utils import is_sail
from sglang.test.kits.basic_api_contract_kit import BasicAPIContractMixin
from sglang.test.kits.basic_decode_correctness_kit import (
    BasicDecodeCorrectnessMixin,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)


class TestSailDeepseekV41E2E(
    BasicAPIContractMixin,
    BasicDecodeCorrectnessMixin,
    CustomTestCase,
):
    """End-to-end serving sanity test for DeepSeek-V4.1-Flash on SAIL (PPU).

    Configure ``SGLANG_TEST_DSV41_MODEL`` to point at a local DeepSeek-V4.1-Flash
    checkpoint. Optional overrides:
    - ``SGLANG_TEST_DSV41_TP_SIZE`` (default: ``8``)
    - ``SGLANG_TEST_DSV41_ATTN_BACKEND`` (default: ``flashmla_mega``)
    - ``SGLANG_TEST_DSV41_ENABLE_CP`` (default: ``1``)
    """

    model_env = "SGLANG_TEST_DSV41_MODEL"
    served_model_name = "sail-deepseek-v41-sanity"
    process = None

    @classmethod
    def setUpClass(cls):
        if not is_sail() or not torch.cuda.is_available():
            raise unittest.SkipTest("SAIL PPU device required.")

        cls.model = os.environ.get(cls.model_env)
        if not cls.model:
            raise unittest.SkipTest(
                f"Set {cls.model_env} to a local DeepSeek-V4.1-Flash checkpoint."
            )

        tp_size = os.environ.get("SGLANG_TEST_DSV41_TP_SIZE", "8")
        dsv4_attn_backend = os.environ.get(
            "SGLANG_TEST_DSV41_ATTN_BACKEND", "flashmla_mega"
        )
        other_args = [
            "--trust-remote-code",
            "--served-model-name",
            cls.served_model_name,
            "--attention-backend",
            "dsv4",
            "--dsv4-attn-backend",
            dsv4_attn_backend,
            "--tp-size",
            tp_size,
            "--cuda-graph-max-bs-decode",
            "8",
            "--cuda-graph-backend-prefill=disabled",
            "--max-running-requests",
            "16",
            "--context-length",
            "4096",
            "--mem-fraction-static",
            "0.80",
        ]
        if os.environ.get("SGLANG_TEST_DSV41_ENABLE_CP", "1") == "1":
            other_args.extend(["--enable-prefill-cp", "--cp-strategy", "interleave"])

        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 4,
            other_args=other_args,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def test_color_completion(self):
        out = self._decode_generate(
            "Q: The three primary colors are red, blue, and ___. "
            "Answer with one word.\nA:",
            max_new_tokens=16,
        )
        self.assertIn("yellow", out.lower())

    def test_multi_request_batch_decode(self):
        prompts = [
            "1 + 1 =",
            "The capital of France is",
            "Water freezes at 0 degrees",
        ]
        resp = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": prompts,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 16},
            },
            timeout=120,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        outputs = resp.json()
        self.assertEqual(len(outputs), len(prompts))
        for item in outputs:
            self.assertTrue(item.get("text", "").strip())


if __name__ == "__main__":
    unittest.main()

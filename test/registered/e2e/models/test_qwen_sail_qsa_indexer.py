"""Run a Qwen QSA checkpoint with SAIL DeepGEMM prefill scoring."""

import io
import os
import unittest

import requests

from sglang.srt.environ import envs
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_ppu_ci(est_time=480, suite="extra-test-1-gpu-ppu")


class TestQwenSailQSAIndexer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not is_sail() or get_device_sm() != 89:
            raise unittest.SkipTest("Requires SAIL M890")
        model = os.environ.get("SGLANG_TEST_QSA_MODEL")
        if not model:
            raise unittest.SkipTest(
                "Set SGLANG_TEST_QSA_MODEL to a local Qwen QSA checkpoint"
            )
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.log = io.StringIO()
        with (
            envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.override(True),
            envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.override(False),
        ):
            cls.process = popen_launch_server(
                model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 2,
                return_stdout_stderr=(cls.log, cls.log),
                other_args=[
                    "--trust-remote-code",
                    "--disable-custom-all-reduce",
                    "--tp-size",
                    os.environ.get("SGLANG_TEST_QSA_TP_SIZE", "1"),
                    "--linear-attn-prefill-backend",
                    "triton",
                    "--linear-attn-decode-backend",
                    "triton",
                    "--cuda-graph-max-bs-decode",
                    "4",
                    "--cuda-graph-backend-prefill=disabled",
                    "--max-running-requests",
                    "4",
                    "--context-length",
                    "8192",
                    "--chunked-prefill-size",
                    "1024",
                ],
            )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def test_sparse_generation(self):
        # Cross the 2048-token selection budget and exercise cached chunks.
        prompt = "The code is 7391. " * 450 + "Repeat the code in digits. The code is"
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {"temperature": 0, "max_new_tokens": 32},
            },
            timeout=180,
        )
        response.raise_for_status()
        result = response.json()
        self.assertGreater(result["meta_info"]["prompt_tokens"], 2048)
        self.assertGreater(result["meta_info"]["completion_tokens"], 1)
        self.assertIn("7391", result["text"])
        # A successful generation through the fallback would hide a missing op.
        self.assertIn(
            "QSA prefill indexer runs on SAIL DeepGEMM fp8_mqa_avg_logits",
            self.log.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()

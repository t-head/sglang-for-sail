"""Run a Qwen QSA checkpoint with the SAIL sparse FA3 interface enabled."""

import io
import unittest

import requests

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_ppu_ci(est_time=480, suite="extra-test-1-gpu-ppu")


class TestQwenSailQSA(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        model = envs.SGLANG_TEST_QSA_MODEL.get()
        if not model:
            raise unittest.SkipTest(
                "Set SGLANG_TEST_QSA_MODEL to a local Qwen QSA checkpoint"
            )
        tp_size = envs.SGLANG_TEST_QSA_TP_SIZE.get()
        if tp_size < 1:
            raise ValueError("SGLANG_TEST_QSA_TP_SIZE must be positive")
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.log = io.StringIO()
        with envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(True):
            cls.process = popen_launch_server(
                model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 2,
                return_stdout_stderr=(cls.log, cls.log),
                other_args=[
                    "--trust-remote-code",
                    "--tp-size",
                    str(tp_size),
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
        self.assertIn("QSA prefill runs on SAIL FA3", self.log.getvalue())
        self.assertIn("QSA paged attention runs on SAIL FA3", self.log.getvalue())


if __name__ == "__main__":
    unittest.main()

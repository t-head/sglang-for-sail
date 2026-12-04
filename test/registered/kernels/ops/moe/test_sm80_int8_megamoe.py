import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=180, suite="extra-test-2-gpu-ppu-sm80")


class TestSm80Int8MegaMoeDistributed(CustomTestCase):
    def test_remote_experts_and_empty_ep_rank(self):
        """Remote routing and an empty sender must be exercised by two SM80 PPU ranks."""
        from sglang.srt.platforms import current_platform

        self.assertTrue(current_platform.is_sail(), "requires the SAIL platform")
        self.assertGreaterEqual(torch.cuda.device_count(), 2, "requires two PPUs")
        for device in range(2):
            self.assertEqual(torch.cuda.get_device_capability(device), (8, 0))
        # Selectively inherit necessary environment variables to avoid leaking unrelated ones.
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            "SGLANG_TEST_MAX_RETRY": "0",
        }
        # Recipe Pods can inherit node ranks; this test uses a local rendezvous.
        for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
            if key in os.environ:
                env[key] = os.environ[key]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                "--nproc-per-node=2",
                str(Path(__file__).resolve()),
                "--worker",
            ],
            env=env,
            check=True,
        )


def run_worker():
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("SM80 INT8 MegaMoE correctness requires two EP ranks")

    from test_int8_kernel import TestSm80Int8MegaMoeKernel

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSm80Int8MegaMoeKernel)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # unittest considers skipped or empty suites successful, but CI must not.
    return int(
        not result.wasSuccessful() or result.testsRun == 0 or bool(result.skipped)
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(run_worker())
    unittest.main(verbosity=2)

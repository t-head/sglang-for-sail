# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSailInductorEnv(unittest.TestCase):
    def test_defaults_before_scheduler_spawn(self):
        from sglang.srt.entrypoints import engine

        workers = "TORCHINDUCTOR_COMPILE_THREADS"
        start = "TORCHINDUCTOR_WORKER_START"
        for version, threads, method, expected in (
            ((3, 12, 3), None, None, "1"),
            ((3, 12, 3), "4", None, "4"),
            ((3, 12, 3), None, "spawn", None),
            ((3, 13, 0), None, None, None),
        ):
            with (
                self.subTest(version=version, threads=threads, method=method),
                patch.dict(os.environ),
                patch.object(engine.sys, "version_info", version),
            ):
                os.environ.pop(workers, None)
                os.environ.pop(start, None)
                if threads is not None:
                    os.environ[workers] = threads
                if method is not None:
                    os.environ[start] = method
                engine._configure_sail_worker_env()
                self.assertEqual(os.environ.get(workers), expected)
                self.assertEqual(os.environ.get(start), method)
                self.assertEqual(os.environ["CUDA_MODULE_LOADING"], "AUTO")


if __name__ == "__main__":
    unittest.main()

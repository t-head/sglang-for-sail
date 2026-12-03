# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path

from recipe_deepgemm_cache import compare, seed


class TestDeepGemmCache(unittest.TestCase):
    def test_seed_is_copied_into_independent_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "seed"
            (source / "cache").mkdir(parents=True)
            kernel = source / "cache" / "kernel"
            kernel.write_bytes(b"trusted kernel")
            kernel.chmod(0o444)
            (source / "locks").mkdir()
            (source / "locks" / "test.lock").touch()

            first, second = root / "first", root / "second"
            seed(source, first, required=True)
            seed(source, second, required=True)
            (first / "cache" / "kernel").write_bytes(b"private update")

            self.assertFalse((first / "locks").exists())
            self.assertEqual(kernel.read_bytes(), b"trusted kernel")
            self.assertEqual((second / "cache" / "kernel").read_bytes(), b"trusted kernel")
            with self.assertRaisesRegex(ValueError, "empty cache"):
                seed(root / "missing", root / "empty", required=True)

    def test_compare_ignores_progress_rounded_to_100_percent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "deepgemm-cold-summary.json").write_text('{"cold_start_s": 50.5}')
            (root / "summary.json").write_text('{"cold_start_s": 10.25}')
            (root / "deepgemm-cold-server.log").write_text(
                "DeepGEMM warmup: 100%|bar| 999/1000 [00:40<00:00, 20it/s]\r"
                "DeepGEMM warmup: 100%|bar| 1000/1000 [00:40<00:00, 20it/s]\n"
            )
            (root / "sglang_serve_fast_full.log").write_text(
                "DeepGEMM warmup: 100%|bar| 1000/1000 [00:01<00:00, 20it/s]\n"
            )

            compare(root)

            report = json.loads((root / "deepgemm-cache-ab.json").read_text())
            self.assertEqual(report["cold"]["warmup_groups"], 1)
            self.assertEqual(report["saved"], {"warmup_s": 39, "cold_start_s": 40.25})

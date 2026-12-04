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
            self.assertEqual(seed(source, first)["files"], 1)
            seed(source, second)
            (first / "cache" / "kernel").write_bytes(b"private update")

            self.assertFalse((first / "locks").exists())
            self.assertEqual(kernel.read_bytes(), b"trusted kernel")
            self.assertEqual((second / "cache" / "kernel").read_bytes(), b"trusted kernel")
            self.assertEqual(seed(root / "missing", root / "empty")["files"], 0)

    def test_compare_ignores_progress_rounded_to_100_percent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "deepgemm-seed.json").write_text('{"files": 1, "copy_s": 0.1}')
            (root / "deepgemm-cold-summary.json").write_text(
                '{"cold_start_s": 50.5, "config_digest": "full"}'
            )
            (root / "summary.json").write_text(
                '{"cold_start_s": 10.25, "config_digest": "2l"}'
            )
            (root / "deepgemm-cold-fast_2l.log").write_text(
                "DeepGEMM warmup: 100%|bar| 999/1000 [00:40<00:00, 20it/s]\r"
                "DeepGEMM warmup: 100%|bar| 1000/1000 [00:40<00:00, 20it/s]\n"
            )
            (root / "deepgemm-cold-fast_full.log").write_text(
                "DeepGEMM warmup: 100%|bar| 1000/1000 [00:05<00:00, 20it/s]\n"
            )
            (root / "sglang_serve_fast_2l.log").write_text(
                "DeepGEMM warmup: 100%|bar| 1000/1000 [00:01<00:00, 20it/s]\n"
            )

            compare(root)

            report = json.loads((root / "deepgemm-cache-ab.json").read_text())
            self.assertEqual(report["cold"]["warmup_groups"], 2)
            self.assertFalse(report["same_config"])
            self.assertEqual(report["saved"], {"warmup_s": 44, "cold_start_s": 40.25})

    def test_case_without_deepgemm_warmup_can_use_empty_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "deepgemm-seed.json").write_text('{"files": 0, "copy_s": 0}')
            for name in ("deepgemm-cold-summary.json", "summary.json"):
                (root / name).write_text('{"cold_start_s": 5, "config_digest": "same"}')
            for name in ("deepgemm-cold-fast_full.log", "sglang_serve_fast_full.log"):
                (root / name).write_text("server ready\n")
            compare(root)
            report = json.loads((root / "deepgemm-cache-ab.json").read_text())
            self.assertTrue(report["same_config"])
            self.assertEqual(report["saved"], {"warmup_s": 0, "cold_start_s": 0})

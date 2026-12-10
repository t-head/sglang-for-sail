# SPDX-License-Identifier: Apache-2.0
"""Exercise the private PPU cache protocol without requiring an accelerator."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recipe_deepgemm_cache as dg


def kernel(root, key, data=b"binary", binary="kernel.cubin"):
    directory = root / "cache" / f"kernel.{key}"
    directory.mkdir(parents=True)
    (directory / "kernel.cu").write_text(key)
    (directory / binary).write_bytes(data)
    return directory


class DeepGemmSeedTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.shared = self.root / "shared"

    def test_upgrade_legacy_seed_and_export_only_new_keys(self):
        kernel(self.shared, "old")
        stage = self.root / "stage"
        private = self.root / "private"
        delta = self.root / "delta"
        dg.seed(self.shared, stage)
        dg.seed(stage, private)
        (private / "cache/kernel.old/kernel.cubin").write_bytes(b"private")
        dg.export(private, delta, stage)
        self.assertFalse(delta.exists())
        kernel(private, "new")
        dg.export(private, delta, stage)
        self.assertEqual(dg.keys(delta), {"kernel.new"})
        dg.publish(delta, self.shared)
        current = (self.shared / "CURRENT").stat().st_ino
        dg.publish(delta, self.shared)
        self.assertEqual(current, (self.shared / "CURRENT").stat().st_ino)
        restored = self.root / "next-pr"
        dg.seed(self.shared, restored)
        self.assertEqual(dg.keys(restored), {"kernel.old", "kernel.new"})
        self.assertEqual(
            (restored / "cache/kernel.old/kernel.cubin").read_bytes(), b"binary"
        )

    def test_parallel_publishers_merge_against_latest_snapshot(self):
        jobs = []
        for key in ("a", "b", "c", "d"):
            delta = self.root / key
            kernel(delta, key, binary="kernel.hgbin")
            kernel(delta, "common", binary="kernel.hgbin")
            jobs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        dg.__file__,
                        "--publish",
                        delta,
                        self.shared,
                    ]
                )
            )
        for job in jobs:
            self.assertEqual(job.wait(timeout=15), 0)
        restored = self.root / "next-pr"
        dg.seed(self.shared, restored)
        self.assertEqual(
            dg.keys(restored), {f"kernel.{k}" for k in ("a", "b", "c", "d", "common")}
        )

    def test_interrupted_switch_keeps_previous_snapshot_and_can_retry(self):
        first = self.root / "first"
        kernel(first, "a")
        dg.publish(first, self.shared)
        second = self.root / "second"
        kernel(second, "b")
        kernel(second, "c")
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                dg.publish(second, self.shared)
        restored = self.root / "reader"
        dg.seed(self.shared, restored)
        self.assertEqual(dg.keys(restored), {"kernel.a"})
        dg.publish(second, self.shared)
        self.assertEqual(dg.snapshot(self.shared), {"kernel.a", "kernel.b", "kernel.c"})

    def test_reject_partial_or_linked_kernels_without_exposing_export(self):
        private = self.root / "private"
        kernel(private, "ok")
        bad = kernel(private, "bad", data=b"") / "kernel.cubin"
        delta = self.root / "delta"
        with self.assertRaises(ValueError):
            dg.export(private, delta, None)
        self.assertFalse(delta.exists())
        bad.unlink()
        bad.symlink_to(__file__)
        with self.assertRaises(ValueError):
            dg.publish(private, self.shared)
        self.assertFalse((self.shared / "CURRENT").exists())
        self.assertFalse((self.shared / "cache").exists())


if __name__ == "__main__":
    unittest.main()

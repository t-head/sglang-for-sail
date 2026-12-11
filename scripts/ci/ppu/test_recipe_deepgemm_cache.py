# SPDX-License-Identifier: Apache-2.0
"""Exercise the private PPU cache protocol without requiring an accelerator."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recipe_deepgemm_cache as dg
import recipe_deepgemm_dispatch as branches
import recipe_deepgemm_usage as usage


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

    def test_current_snapshot_replaces_one_key_and_reclaims_files(self):
        for name in ("keep", "old"):
            kernel(self.shared, name)
        stage = self.root / "stage"
        private = self.root / "private"
        dg.restore(self.shared, stage)
        dg.seed(stage, private)
        kernel(private, "new")
        hits = self.root / "hits"
        hits.write_text('["kernel.keep"]')
        delta = self.root / "delta"
        dg.export(private, delta, stage, hits)
        self.assertEqual(dg.keys(delta), {"kernel.new"})
        dg.publish(delta, self.shared, baseline=stage)
        expected = {"kernel.keep", "kernel.new"}
        self.assertEqual(dg.snapshot(self.shared), expected)
        self.assertEqual(dg.keys(self.shared), expected)
        self.assertFalse((self.shared / "cache/kernel.old").exists())

    def test_no_new_keys_can_still_retire_all_or_some(self):
        kernel(self.shared, "a")
        kernel(self.shared, "b")
        stage = self.root / "stage"
        dg.restore(self.shared, stage)
        hits = self.root / "hits"
        delta = self.root / "delta"
        with self.assertRaises(FileNotFoundError):
            dg.export(stage, delta, stage, hits)
        self.assertFalse(delta.exists())
        delta.mkdir()
        with self.assertRaises(FileNotFoundError):
            dg.publish(delta, self.shared)
        self.assertEqual(len(dg.keys(self.shared)), 2)
        for i, names in enumerate([["kernel.b"], []]):
            hits.write_text(json.dumps(names))
            export = self.root / str(i)
            dg.export(stage, export, stage, hits)
            dg.publish(export, self.shared, baseline=stage)
            self.assertEqual(dg.keys(self.shared), set(names))
            self.assertEqual(dg.snapshot(self.shared), set(names))

    def test_overlapping_refresh_recovers_retired_hit_from_its_stage(self):
        kernel(self.shared, "a")
        kernel(self.shared, "b")
        stage = self.root / "stage"
        dg.restore(self.shared, stage)
        for name in ("a", "b"):
            delta = self.root / name
            delta.mkdir()
            (delta / "USED").write_text(json.dumps(["kernel." + name]))
            dg.publish(delta, self.shared, baseline=stage)
        self.assertEqual(dg.keys(self.shared), {"kernel.b"})
        self.assertEqual(
            (self.shared / "cache/kernel.b/kernel.cubin").read_bytes(), b"binary"
        )

    def test_failed_switch_does_not_remove_previous_kernels(self):
        kernel(self.shared, "old")
        first = self.root / "first"
        kernel(first, "keep")
        (first / "USED").write_text('["kernel.keep", "kernel.old"]')
        dg.publish(first, self.shared)
        delta = self.root / "delta"
        kernel(delta, "new")
        (delta / "USED").write_text('["kernel.new"]')
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                dg.publish(delta, self.shared)
        restored = self.root / "reader"
        dg.restore(self.shared, restored)
        self.assertEqual(dg.keys(restored), {"kernel.old", "kernel.keep"})

    @unittest.skipUnless(sys.platform == "linux", "PPU workers use Linux inotify")
    def test_usage_tracks_child_binary_opens_and_excludes_untouched_copies(self):
        a = kernel(self.shared, "a")
        b = kernel(self.shared, "b")
        hits = self.root / "hits"
        with usage.track_usage(self.shared, hits):
            (b / "kernel.cu").read_bytes()
            subprocess.run(
                ["cat", a / "kernel.cubin"], stdout=subprocess.DEVNULL, check=True
            )
        self.assertEqual(dg.read_keys(hits), {"kernel.a"})

    def test_incomplete_trace_cannot_be_used_for_eviction(self):
        overflow = usage.EVENT.pack(-1, 0x4000, 0, 0)
        with patch.object(os, "read", return_value=overflow):
            with self.assertRaises(ValueError):
                usage.opened_keys(1, {})
        hits = self.root / "hits"
        with patch.object(usage.ctypes, "CDLL", side_effect=OSError("unsupported")):
            with usage.track_usage(self.shared, hits):
                kernel(self.shared, "still-runs")
        self.assertFalse(hits.exists())

    def test_delete_is_scoped_and_late_dispatch_cannot_recreate_cache(self):
        seeds = self.root / ".deepgemm-seeds-v2"
        dispatch = seeds / "dispatch"
        ref = "refs/heads/topic/one"
        target = branches.branch_dir(dispatch, ref)
        other = branches.branch_dir(dispatch, ref + "-other")
        protected = seeds / "protected"
        for directory in (target, other, protected):
            kernel(directory / "image/board/8/model", "a")
        (other / "image/board/8/model/USED").write_text('["kernel.a"]')
        (target / "link").symlink_to(protected, target_is_directory=True)
        event = {"ref_type": "branch", "ref": "topic/one"}
        with patch.object(branches, "branch_head", return_value=None):
            branches.delete_branch(self.root, dict(event, ref_type="tag"))
            self.assertTrue(target.exists())
            branches.delete_branch(self.root, event)
            branches.delete_branch(self.root, event)
            with patch.dict(
                os.environ,
                GITHUB_EVENT_NAME="workflow_dispatch",
                GITHUB_REF=ref,
                GITHUB_SHA="a" * 40,
                PPU_CI_SOURCE_SHA="a" * 40,
            ):
                with self.assertRaises(ValueError):
                    dg.publish(
                        other / "image/board/8/model", target / "image/board/8/model"
                    )
        self.assertFalse(target.exists())
        for directory in (other, protected):
            self.assertEqual(dg.keys(directory / "image/board/8/model"), {"kernel.a"})

    def test_recreated_branch_or_lookup_failure_preserves_cache(self):
        dispatch = self.root / ".deepgemm-seeds-v2/dispatch"
        target = branches.branch_dir(dispatch, "refs/heads/reused")
        kernel(target, "a")
        event = {"ref_type": "branch", "ref": "reused"}
        with patch.object(branches, "branch_head", return_value="a" * 40):
            branches.delete_branch(self.root, event)
        with patch.object(branches, "branch_head", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                branches.delete_branch(self.root, event)
        self.assertEqual(dg.keys(target), {"kernel.a"})

    def test_upgrade_legacy_seed_and_export_only_new_keys(self):
        kernel(self.shared, "old")
        stage = self.root / "stage"
        private = self.root / "private"
        delta = self.root / "delta"
        dg.seed(self.shared, stage)
        dg.seed(stage, private)
        (private / "cache/kernel.old/kernel.cubin").write_bytes(b"private")
        hits = self.root / "hits"
        hits.write_text('["kernel.old"]')
        kernel(private, "new")
        dg.export(private, delta, stage, hits)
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

    def test_parallel_publishers_leave_one_complete_usage_set(self):
        jobs = []
        for key in ("a", "b", "c", "d"):
            delta = self.root / key
            kernel(delta, key, binary="kernel.hgbin")
            kernel(delta, "common", binary="kernel.hgbin")
            (delta / "USED").write_text(json.dumps(["kernel." + key, "kernel.common"]))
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
        selected = dg.keys(restored)
        self.assertEqual(dg.keys(self.shared), selected)
        self.assertIn("kernel.common", selected)
        self.assertEqual(len(selected), 2)

    def test_interrupted_switch_keeps_previous_snapshot_and_can_retry(self):
        first = self.root / "first"
        kernel(first, "a")
        (first / "USED").write_text('["kernel.a"]')
        dg.publish(first, self.shared)
        second = self.root / "second"
        kernel(second, "b")
        kernel(second, "c")
        (second / "USED").write_text('["kernel.a", "kernel.b", "kernel.c"]')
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
        hits = self.root / "hits"
        hits.write_text("[]")
        with self.assertRaises(ValueError):
            dg.export(private, delta, None, hits)
        self.assertFalse(delta.exists())
        bad.unlink()
        bad.symlink_to(__file__)
        (private / "USED").write_text('["kernel.ok", "kernel.bad"]')
        with self.assertRaises(ValueError):
            dg.publish(private, self.shared)
        self.assertFalse((self.shared / "CURRENT").exists())
        self.assertFalse((self.shared / "cache").exists())


if __name__ == "__main__":
    unittest.main()

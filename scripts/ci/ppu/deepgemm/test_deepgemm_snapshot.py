# SPDX-License-Identifier: Apache-2.0
"""Filesystem and recipe tests for the shared DeepGEMM protocol."""

import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import deepgemm_snapshot as dg
import publish_deepgemm_snapshot as writer

HERE = Path(__file__).resolve().parent


def key(index):
    return f"kernel.gemm.{index:032x}"


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = dg.namespace(self.root, "sdk", "lib+1", "board")

    def source(self, i, binary="kernel.cubin"):
        path = self.root / str(i)
        entry = path / "cache" / key(i)
        entry.mkdir(parents=True)
        (entry / "kernel.cu").write_text("source")
        (entry / binary).write_text(f"binary-{i}")
        return path

    def test_incremental_rollback_and_collection(self):
        versions = []
        for i in range(5):
            if i == 3:
                writer.rollback(self.store, versions[1])
                target = self.root / "rollback"
                self.assertEqual(dg.restore(self.store, target), 2)
                self.assertFalse((target / "cache" / key(2)).exists())
                writer.rollback(self.store, versions[2])
            versions.append(writer.publish(self.store, self.source(i)))
        snapshots = self.store / "snapshots"
        self.assertEqual(writer.revisions(snapshots), versions[-3:])
        self.assertEqual(dg.current(self.store), versions[-1])
        files = list(snapshots.glob("*/cache/*/kernel.cubin"))
        self.assertEqual(len(files), 12)
        self.assertEqual(len({f.stat().st_ino for f in files}), 5)
        private = self.root / "private"
        self.assertEqual(dg.restore(self.store, private), 5)
        (private / "cache" / key(0) / "kernel.cubin").write_bytes(b"changed")
        writer.verify(*dg.manifest(self.store, versions[-1]))

    def test_duplicate_and_conflicting_sources_keep_the_published_kernel(self):
        original = self.source(1)
        head = writer.publish(self.store, original)
        old, manifest = dg.manifest(self.store, head)
        entry = original / "cache" / key(1)
        (entry / "kernel.cubin").write_bytes(b"independent build")
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            self.assertEqual(writer.publish(self.store, original), head)
            self.assertEqual(log.getvalue(), "")
        (entry / "kernel.cu").write_bytes(b"different source")
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            self.assertEqual(writer.publish(self.store, original), head)
            self.assertIn(f"source mismatch for {key(1)}", log.getvalue())
        (self.source(2) / "cache" / key(2)).rename(entry.with_name(key(2)))
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            latest = writer.publish(self.store, original)
            self.assertIn(f"source mismatch for {key(1)}", log.getvalue())
        self.assertEqual(writer.revisions(self.store / "snapshots"), [head, latest])
        new, merged = dg.manifest(self.store, latest)
        self.assertEqual(set(merged), {key(1), key(2)})
        self.assertEqual(merged[key(1)], manifest[key(1)])
        for name in manifest[key(1)]:
            self.assertTrue((old / key(1) / name).samefile(new / key(1) / name))
        self.assertEqual(dg.restore(self.store, self.root / "read"), 2)

    def test_duplicate_cannot_mask_corrupt_published_bytes(self):
        source = self.source(1)
        head = writer.publish(self.store, source)
        path, _ = dg.manifest(self.store, head)
        binary = path / key(1) / "kernel.cubin"
        binary.unlink()
        binary.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            writer.publish(self.store, source)
        self.assertEqual(dg.current(self.store), head)

    def test_failed_switch_preserves_head(self):
        first = self.source(1)
        head = writer.publish(self.store, first)
        self.assertEqual(writer.publish(self.store, first), head)
        with patch.object(writer, "select", side_effect=OSError):
            with self.assertRaises(OSError):
                writer.publish(self.store, self.source(2))
        self.assertEqual(dg.current(self.store), head)
        self.assertEqual(dg.restore(self.store, self.root / "read"), 1)
        with writer.writer(self.store):
            with self.assertRaises(TimeoutError):
                with writer.writer(self.store, timeout=0):
                    self.fail("lock was stolen")

    def test_failed_switches_do_not_displace_published_revisions(self):
        inputs = [self.source(i) for i in range(4)]
        versions = self.store / "snapshots"

        def fail_switch():
            with patch.object(writer, "select", side_effect=OSError):
                with self.assertRaises(OSError):
                    writer.publish(self.store, inputs[3])

        fail_switch()
        self.assertEqual(writer.revisions(versions), [])
        published = [writer.publish(self.store, s) for s in inputs[:3]]
        fail_switch()
        fail_switch()
        self.assertEqual(writer.revisions(versions), published)
        self.assertEqual(dg.current(self.store), published[-1])
        latest = writer.publish(self.store, inputs[-1])
        self.assertEqual(writer.revisions(versions), [*published[1:], latest])
        self.assertEqual(dg.restore(self.store, self.root / "read"), 4)

    def test_recover_interrupted_publication_and_expiration(self):
        inputs = [self.source(i) for i in range(4)]
        names = [writer.publish(self.store, s) for s in inputs[:3]]
        versions = self.store / "snapshots"
        # Simulate interruption before and after the atomic pointer switch.
        active = versions / names[-1] / ".pending"
        active.touch()
        orphan = versions / "v000000000004"
        orphan.mkdir()
        (orphan / ".pending").touch()
        (versions / ".building").mkdir()
        self.assertEqual(writer.publish(self.store, inputs[0]), names[-1])
        self.assertFalse(active.exists())
        self.assertFalse(orphan.exists())
        self.assertFalse((versions / ".building").exists())
        self.assertEqual(writer.revisions(versions), names)

        with patch.object(writer.shutil, "rmtree", side_effect=OSError("busy")):
            latest = writer.publish(self.store, inputs[3])
        self.assertEqual(dg.current(self.store), latest)
        self.assertFalse((versions / names[0]).exists())
        self.assertTrue((versions / ".expired").exists())
        self.assertEqual(dg.restore(self.store, self.root / "read"), 4)
        self.assertEqual(writer.publish(self.store, inputs[3]), latest)
        self.assertFalse((versions / ".expired").exists())
        self.assertEqual(writer.revisions(versions), [*names[1:], latest])

    def test_reject_unsafe_or_corrupt_snapshots(self):
        with self.assertRaises(ValueError):
            dg.namespace(self.root, "..", "lib", "board")
        source = self.source(1, "kernel.hgbin")
        revision = writer.publish(self.store, source)
        path, _ = dg.manifest(self.store, revision)
        bad = path / key(1) / "kernel.hgbin"
        bad.unlink()
        bad.symlink_to(source / "cache" / key(1) / bad.name)
        target = self.root / "private"
        with self.assertRaises(ValueError):
            dg.restore(self.store, target)
        bad.unlink()
        bad.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            dg.restore(self.store, target)
        self.assertFalse((target / "cache").exists())
        with self.assertRaises(ValueError):
            writer.rollback(self.store, "../outside")
        (self.store / "current").unlink()
        (self.store / "current").symlink_to("../outside")
        with self.assertRaises(ValueError):
            dg.restore(self.store, target)

    def test_publishers_merge_after_locking(self):
        cli = [
            sys.executable,
            str(HERE / "publish_deepgemm_snapshot.py"),
            "--root",
            str(self.root),
            "--sdk",
            "sdk",
            "--version",
            "lib+1",
            "--board",
            "board",
            "--publish",
        ]
        first, second = self.source(1), self.source(2)
        for source in (first, second):
            common = source / "cache" / key(3)
            common.mkdir()
            (common / "kernel.cu").write_text("shared source")
            (common / "kernel.cubin").write_text(source.name)
        with subprocess.Popen([*cli, str(first)]) as proc:
            subprocess.run([*cli, str(second)], check=True)
            self.assertEqual(proc.wait(timeout=15), 0)
        self.assertEqual(dg.restore(self.store, self.root / "private"), 3)
        snapshots = self.store / "snapshots"
        first, last = writer.revisions(snapshots)
        shared = Path("cache") / key(3) / "kernel.cubin"
        self.assertTrue(
            (snapshots / first / shared).samefile(snapshots / last / shared)
        )

    def test_reader_retries_a_collected_snapshot(self):
        writer.publish(self.store, self.source(1))
        real = dg.manifest
        with patch.object(
            dg,
            "manifest",
            side_effect=[FileNotFoundError(), real(self.store, dg.current(self.store))],
        ):
            self.assertEqual(dg.restore(self.store, self.root / "restored"), 1)

    def test_recipes_share_only_the_read_only_seed(self):
        writer.publish(self.store, self.source(1))
        for mode, version in (
            ("fast_sanity", "lib+1"),
            ("light_perf", "lib+1"),
            ("fast_sanity", "missing"),
        ):
            work = self.root / (mode + version)
            work.mkdir()
            env = dict(
                os.environ,
                GITHUB_WORKSPACE=str(work),
                RECIPE_NNODES="1",
                EXPECTED_IMAGE_DIGEST="sha256:" + "a" * 64,
                MODEL_KEY="test",
                PPU_CI_BOARD="board",
                RECIPE_PPU_COUNT="1",
                PPU_CI_LIGHT_PERF_CASE_IDS="prefill decode",
                PPU_CI_DEEPGEMM_SNAPSHOT_ROOT=str(self.root),
                PPU_CI_DEEPGEMM_SDK="sdk",
                PPU_CI_DEEPGEMM_VERSION=version,
                GITHUB_EVENT_NAME="push",
                GITHUB_REF_PROTECTED="true",
                GITHUB_SHA="sha",
                PPU_CI_SOURCE_SHA="sha",
            )
            subprocess.run(
                [
                    "bash",
                    "-euc",
                    """
                exec 3>&1
                source "$1/runner.sh"
                deepgemm_prepare "$2" "$GITHUB_WORKSPACE/legacy"
                [[ -z "$deepgemm_seed_publish" ]]
                source_dir=$GITHUB_WORKSPACE
                artifact_dir=$GITHUB_WORKSPACE
                cleanup_dirs=()
                source "$source_dir/.ppu-deepgemm-runtime/worker.sh"
                for id in prefill decode; do
                    if [[ "$2" == light_perf ]]; then
                        read -r PPU_CI_DEEPGEMM_SEED_MODE < "$source_dir/.ppu-deepgemm-seed/$id/MODE"
                    fi
                    deepgemm_worker_prepare "$id"
                    [[ "$DG_JIT_CACHE_DIR" == "$SGLANG_DG_CACHE_DIR" && "$DG_CACHE_DIR" == "$DG_JIT_CACHE_DIR" ]]
                    file="$DG_CACHE_DIR/cache/$3/kernel.cubin"
                    if [[ "$PPU_CI_DEEPGEMM_VERSION" == missing ]]; then
                        [[ "$seed_mode" == private && ! -e "$file" ]]
                    else
                        [[ "$seed_mode" == shared && "$(cat "$file")" == binary-1 ]]
                        echo private > "$file"
                    fi
                done
                rm -rf -- "${cleanup_dirs[@]}"
            """,
                    "bash",
                    str(HERE),
                    mode,
                    key(1),
                ],
                env=env,
                check=True,
            )
        writer.verify(*dg.manifest(self.store, dg.current(self.store)))


if __name__ == "__main__":
    unittest.main()

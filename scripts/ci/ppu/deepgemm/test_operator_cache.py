# SPDX-License-Identifier: Apache-2.0
"""Native RTC artifacts and the shared operator snapshot protocol."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import operator_cache as cache
import operator_snapshot as snap
import publish_operator_snapshot as writer
import snapshot_pod as pod

HERE = Path(__file__).resolve().parent
SDK = "2.2.2-abcdef"
BOARD = "ZW-M890P"
CHIP = "PPU0015"
RTC = snap.RTC


def binary(i):
    return f"{CHIP}/{SDK}_{i}_gemm_ktype0_dtypeBF16xBF16xFP32.bin"


def write(root, key, data=b"binary"):
    path = root / "cache" / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class OperatorCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "operator_cache"
        self.dg = self.root / "deepgemm"
        self.rtc = self.root / "rtc"
        self.store = snap.namespace(self.rtc, SDK, None, BOARD, RTC)

    def publish(self, i):
        source = self.base / f"input-{i}"
        write(source, binary(i))
        return writer.publish(self.store, source, RTC)

    def test_only_flashinfer_build_includes_the_pinned_image(self):
        digest = "sha256:" + "d" * 64
        with (
            patch.object(
                cache.subprocess,
                "check_output",
                return_value=f"Release version {SDK}\n",
            ),
            patch.object(cache, "version", return_value="1.0"),
            patch.dict(os.environ, PPU_CI_FLASHINFER_IMAGE=digest),
        ):
            for op in snap.OPERATORS.values():
                metadata = cache.runtime_build(op)
                self.assertEqual(digest in metadata, op is snap.FlashInfer)
                self.assertEqual(metadata.splitlines()[0], SDK)
            os.environ["PPU_CI_FLASHINFER_IMAGE"] = "unknown"
            with self.assertRaisesRegex(ValueError, "pinned runtime"):
                cache.store_for(
                    self.root,
                    cache.runtime_build(snap.FlashInfer),
                    BOARD,
                    snap.FlashInfer,
                )

    def test_native_layout_additive_merge_rollback_and_retention(self):
        revisions = [self.publish(i) for i in range(4)]
        versions = self.store / "snapshots"
        self.assertEqual(writer.revisions(versions), revisions[1:])
        self.assertTrue(
            (versions / revisions[1] / "cache" / binary(0)).samefile(
                versions / revisions[-1] / "cache" / binary(0)
            )
        )
        self.assertEqual(writer.rollback(self.store, revisions[1], RTC), revisions[1])
        self.assertEqual(snap.restore(self.store, self.base / "private", RTC), 2)
        self.assertEqual(
            (self.base / "private/cache" / binary(0)).read_bytes(), b"binary"
        )
        self.assertEqual(self.publish(1), revisions[1])
        self.assertFalse((self.dg / "v1").exists())
        for sdk, board in (("other", BOARD), (SDK, "OAM-810E")):
            self.assertFalse(snap.namespace(self.rtc, sdk, None, board, RTC).exists())

    def test_conflict_keeps_previous_binary_and_adds_other_keys(self):
        self.publish(1)
        source = self.base / "second"
        write(source, binary(1), b"different")
        write(source, binary(2))
        warnings = StringIO()
        with redirect_stderr(warnings):
            writer.publish(self.store, source, RTC)
        self.assertIn("RTC binary mismatch", warnings.getvalue())
        self.assertEqual(snap.restore(self.store, self.base / "new", RTC), 2)
        self.assertEqual((self.base / "new/cache" / binary(1)).read_bytes(), b"binary")

    def test_concurrent_publishers_merge_without_overwrite(self):
        processes = []
        for i in (1, 2):
            source = self.base / str(i)
            write(source, binary(0))
            write(source, binary(i))
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-IB",
                        HERE / "publish_operator_snapshot.py",
                        "--operator",
                        "rtc",
                        "--root",
                        self.rtc,
                        "--board",
                        BOARD,
                        "--sdk",
                        SDK,
                        "--publish",
                        source,
                    ]
                )
            )
        self.assertEqual([p.wait(timeout=15) for p in processes], [0, 0])
        self.assertEqual(snap.restore(self.store, self.base / "new", RTC), 3)

    def test_invalid_key_symlink_or_corruption_never_reaches_private_cache(self):
        head = self.publish(1)
        folder = self.store / "snapshots" / head
        record = folder / "manifest.json"
        original = record.read_bytes()
        for key in (
            "../a.bin",
            "PPU0015/../a.bin",
            "/tmp/a.bin",
            "PPU0015/extra/a.bin",
            "PPU0015/other.bin",
            "PPU0015/a.so",
        ):
            record.write_text(json.dumps({key: {Path(binary(1)).name: "0" * 64}}))
            with self.assertRaises(ValueError):
                snap.restore(self.store, self.base / "private", RTC)
        record.write_bytes(original)
        obj = folder / "cache" / binary(1)
        obj.chmod(0o644)
        obj.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            snap.restore(self.store, self.base / "private", RTC)
        self.assertFalse((self.base / "private/cache").exists())
        source = self.base / "bad"
        bad = write(source, binary(2))
        bad.unlink()
        bad.symlink_to(obj)
        with self.assertRaises(ValueError):
            writer.publish(self.store, source, RTC)
        bad.unlink()
        bad.parent.rmdir()
        bad.parent.symlink_to(obj.parent)
        with self.assertRaises(ValueError):
            writer.publish(self.store, source, RTC)

    def test_delta_only_adds_new_files_and_rechecks_sdk(self):
        self.publish(1)
        private = self.base / "private"
        baseline = self.base / "baseline"
        export = self.base / "delta"
        with (
            patch.dict(os.environ, PPU_CI_BOARD=BOARD),
            patch.object(cache, "runtime_build", return_value=SDK + "\n") as build,
        ):
            with self.assertRaises(PermissionError):
                cache.seed_shared(self.rtc, private, baseline, RTC)
            with patch.object(os, "access", side_effect=lambda p, m: m != os.W_OK):
                cache.seed_shared(self.rtc, private, baseline, RTC)
            write(private, binary(1), b"changed")
            write(private, f"{CHIP}/temporary.lock")
            cache.export_delta(private, export, baseline, RTC)
            self.assertFalse(export.exists())
            write(private, binary(2))
            build.return_value = "different\n"
            with self.assertRaises(ValueError):
                cache.export_delta(private, export, baseline, RTC)
            build.return_value = SDK + "\n"
            cache.export_delta(private, export, baseline, RTC)
            self.assertEqual(list(writer.inspect_input(export, RTC)), [binary(2)])
            self.assertEqual((export / "BUILD").read_text(), SDK + "\n")

    def test_worker_handles_failed_adapter_independently(self):
        stage = self.base / "stage"
        stage.mkdir()
        self.dg.mkdir(parents=True)
        self.rtc.mkdir()
        (stage / "ROOT").write_text(str(self.root))
        (stage / "OPERATORS").write_text("deepgemm,rtc")
        private = self.base / "private"
        delta = self.base / "delta"

        def build(op):
            if op is snap.DeepGEMM:
                raise cache.PackageNotFoundError("deep-gemm")
            return SDK + "\n"

        with (
            patch.dict(os.environ, PPU_CI_BOARD=BOARD),
            patch.object(cache, "runtime_build", side_effect=build),
        ):
            with (
                patch.object(os, "access", side_effect=lambda p, m: m != os.W_OK),
                patch.object(
                    sys, "argv", ["test", "prepare", str(stage), str(private)]
                ),
            ):
                cache.main()
            write(private / "rtc", binary(1))
            with patch.object(
                sys, "argv", ["test", "export", str(private), str(delta)]
            ):
                cache.main()
        self.assertFalse((delta / "deepgemm").exists())
        self.assertEqual(list(writer.inspect_input(delta / "rtc", RTC)), [binary(1)])

    def test_cpu_only_plans_selected_mounts_and_rejects_unknown_names(self):
        run = self.base / "output"
        env = dict(
            PPU_CI_OPERATOR_CACHE_ROOT=str(self.root),
            PPU_CI_OPERATOR_CACHES="deepgemm,rtc",
            GITHUB_EVENT_NAME="pull_request_target",
            GITHUB_RUN_ID="43",
            GITHUB_RUN_ATTEMPT="1",
            TIER="fast_sanity",
            PPU_CI_SOURCE_SHA="a" * 40,
            GITHUB_OUTPUT=str(run),
        )
        with patch.dict(os.environ, env), patch.object(pod, "PLAN", self.base / "plan"):
            pod.setup()
            plan = json.loads(pod.PLAN.read_text())
            self.assertFalse(plan["eligible"])
            self.assertEqual(plan["root"], str(self.root))
            self.assertEqual(pod.stores(plan), {snap.DeepGEMM: self.dg, RTC: self.rtc})
            self.assertIn(
                f"publish_mount={self.dg}/v1:{self.dg}/v1:rw,{self.rtc}/v1:{self.rtc}/v1:rw\n",
                run.read_text(),
            )
            self.assertFalse(self.root.exists())
            for invalid in ("rtc,rtc", "", "deepgemm,../", "rtc\nother"):
                with self.assertRaises(ValueError):
                    cache.operators(invalid)

    def test_private_rtc_config_preserves_other_flags_and_original(self):
        first = self.base / "sdk"
        first.mkdir()
        settings = "USE_RTC=1\n RTC_CACHE_PATH = /bad\nRTC_CACHE_ENABLE=0\n"
        (first / "acompute.cfg").write_text(settings)
        (first / "other.cfg").write_text("PRIVATE=1")
        private = self.base / "case"
        private.mkdir()
        with patch.dict(os.environ, ALIPPU_CONFIG_PATH=str(first)):
            cache.configure_rtc(private)
        cfg = private / "config/acompute.cfg"
        self.assertEqual(
            cfg.read_text(),
            f"USE_RTC=1\nRTC_CACHE_ENABLE=0\nRTC_CACHE_PATH={private}/cache\n",
        )
        self.assertTrue((private / "cache").is_dir())
        self.assertEqual((first / "acompute.cfg").read_text(), settings)
        self.assertEqual((private / "config/other.cfg").read_text(), "PRIVATE=1")

    def test_wrong_sdk_in_rtc_filename_cannot_publish(self):
        source = self.base / "unexpected"
        write(source, binary(12).replace(SDK, "other"))
        with self.assertRaises(ValueError):
            writer.publish(self.store, source, RTC)
        self.assertFalse(self.store.exists())

    def test_rtc_chip_dirs_ready_before_ranks_on_cold_and_partial_restore(self):
        expected = {"PPU0010", "PPU0015", "PPU0017", "PPU0020"}
        for warm in (False, True):
            with self.subTest(warm=warm):
                private = self.base / ("warm" if warm else "cold")
                private.mkdir()
                if warm:
                    self.publish(1)
                    snap.restore(self.store, private, RTC)
                cache.configure_rtc(private)
                root = private / "cache"
                self.assertEqual({p.name for p in root.iterdir()}, expected)
                for chip in expected:
                    self.assertTrue((root / chip).is_dir())
                    self.assertTrue(os.access(root / chip, os.W_OK | os.X_OK))
                keys = [k for k, _ in RTC.scan(root, strict=True)]
                self.assertEqual(keys, [binary(1)] if warm else [])
                if warm:
                    self.assertEqual((root / binary(1)).read_bytes(), b"binary")
                baseline = private / "baseline"
                baseline.mkdir()
                (baseline / "BUILD").write_text(SDK + "\n")
                (baseline / "CURRENT").write_text("\n".join(keys))
                with patch.object(cache, "runtime_build", return_value=SDK + "\n"):
                    cache.export_delta(private, private / "delta", baseline, RTC)
                self.assertFalse((private / "delta").exists())

    def test_rtc_chip_directory_cannot_redirect_worker(self):
        private = self.base / "private"
        (private / "cache").mkdir(parents=True)
        (private / "cache" / CHIP).symlink_to(self.base, target_is_directory=True)
        with self.assertRaises(ValueError):
            cache.configure_rtc(private)
        self.assertFalse((private / "config/acompute.cfg").exists())

    def test_worker_wrapper_routes_rtc_before_child_and_only_exports_on_success(self):
        stage = self.base / ".ppu-deepgemm-seed"
        stage.mkdir()
        (stage / "ROOT").write_text(str(self.root))
        (stage / "OPERATORS").write_text("deepgemm,rtc")
        self.rtc.mkdir(parents=True)
        compiler = self.base / "hgcc"
        compiler.write_text(f"#!/bin/sh\necho 'Release version {SDK}'\n")
        compiler.chmod(0o755)
        self.publish(1)
        for path in (self.rtc, self.store):
            path.chmod(0o555)
            self.addCleanup(path.chmod, 0o755)
        env = {
            **os.environ,
            "PATH": str(self.base) + os.pathsep + os.environ["PATH"],
            "PPU_CI_BOARD": BOARD,
            "TMPDIR": str(self.base),
        }
        (self.base / "bench.sh").write_text("""
set -eu
target=$(sed -n 's/^RTC_CACHE_PATH=//p' "$ALIPPU_CONFIG_PATH/acompute.cfg")
for chip in PPU0010 PPU0015 PPU0017 PPU0020; do
    test -d "$target/$chip" && test -w "$target/$chip" || exit 8
done
test -r "$target/$1"
echo compiled > "$target/$2"
exit "$3"
""")
        for label, mode, rc in (
            ("pr", "shared", 0),
            ("failed", "shared_update", 9),
            ("pass", "shared_update", 0),
        ):
            args = [
                "bash",
                "-euc",
                """
source_dir=$PWD
artifact_dir=$PWD/$2
cleanup_dirs=()
source "$1/worker.sh"
deepgemm_worker_prepare
deepgemm_worker_run -- bash bench.sh "$3" "$4" "$5"
""",
                "check",
                HERE,
                label,
                binary(1),
                binary(2),
                str(rc),
            ]
            if os.geteuid() == 0:
                args = ["setpriv", "--bounding-set=-dac_override", *args]
            result = subprocess.run(
                args,
                cwd=self.base,
                capture_output=True,
                text=True,
                env={**env, "PPU_CI_DEEPGEMM_SEED_MODE": mode},
            )
            self.assertEqual(result.returncode, rc, result.stdout + result.stderr)
            delta = self.base / label / "deepgemm-cache-export/rtc"
            if label == "pass":
                self.assertEqual(list(writer.inspect_input(delta, RTC)), [binary(2)])
            else:
                self.assertFalse(delta.exists())

    def test_pod_publishes_only_approved_rank_and_isolates_bad_exports(self):
        plan = dict(
            root=str(self.root),
            operators="deepgemm,rtc",
            tier="model_sanity",
            run="42-1",
            eligible=True,
            cases=[[BOARD, "model", 0, "", "c" * 32, "sha256:" + "a" * 64]],
        )
        base = self.dg / ".ci-runs/42-1/model_sanity"
        exports = base / BOARD / "model/exports" / ("c" * 32)
        for i in (0, 1):
            source = (
                self.rtc
                / ".ci-runs/42-1/model_sanity"
                / BOARD
                / "model/exports"
                / ("c" * 32)
                / f"rank-{i}/rtc"
            )
            write(source, binary(i))
            (source / "BUILD").write_text(SDK + "\n")
        bad = exports / "rank-0/deepgemm"
        bad.mkdir(parents=True)
        (bad / "BUILD").write_text("../x\nlib\n")
        mounts = {self.dg / "v1", self.rtc / "v1"}
        with patch.object(os, "access", side_effect=lambda p, m: Path(p) in mounts):
            with self.assertRaisesRegex(ValueError, "incomplete publication"):
                pod.publish(plan)
        self.assertEqual(snap.restore(self.store, self.base / "private", RTC), 1)
        self.assertTrue((self.base / "private/cache" / binary(0)).is_file())
        for op, scope in pod.scratch_paths(plan).items():
            pod.clean_tier(scope.parent.parent, scope)
            self.assertFalse(scope.exists())
        self.assertFalse(base.exists())
        self.assertEqual(snap.restore(self.store, self.base / "new", RTC), 1)

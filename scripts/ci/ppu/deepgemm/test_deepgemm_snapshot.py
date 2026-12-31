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

import operator_cache as cache
import operator_snapshot as dg
import publish_operator_snapshot as writer

HERE = Path(__file__).resolve().parent


def key(index):
    return f"kernel.gemm.{index:032x}"


def fixture_bash():
    # A root test container otherwise bypasses chmod on the temporary store.
    if os.geteuid() == 0:
        return ["setpriv", "--bounding-set=-dac_override", "bash"]
    return ["bash"]


# Model the same NAS path with different access for the runner and worker.
# Only the test fixture switches permissions. The actual Pod never changes them.
READ_ONLY = """
operator_root=$PPU_CI_OPERATOR_CACHE_ROOT
store=$operator_root/deepgemm
if [[ -z "${WRITABLE_WORKER:-}" ]]; then
    chmod 555 "$store"
    for dir in "$store"/v1/*/*/board; do
        [[ ! -d "$dir" ]] || chmod 555 "$dir"
    done
fi
unset PPU_CI_OPERATOR_CACHE_ROOT
"""
WRITABLE = """
export PPU_CI_OPERATOR_CACHE_ROOT=$operator_root
chmod 755 "$store"
for dir in "$store"/v1/*/*/board; do
    [[ ! -d "$dir" ]] || chmod 755 "$dir"
done
"""


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = dg.namespace(self.root, "sdk", "lib+1", "board")
        self.dg_root = self.root / "deepgemm"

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

    def test_ci_duplicate_warns_but_a_real_update_still_checks_retained_files(self):
        source = self.source(1)
        head = writer.publish(self.store, source)
        entry = source / "cache" / key(1)
        (entry / "kernel.cu").write_text("changed")
        batch = writer.Batch(self.store, dg.DeepGEMM)
        batch.add(source)
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            self.assertIsNone(writer.commit(batch, skip_unchanged=True))
            self.assertIn(f"source mismatch for {key(1)}", log.getvalue())
        self.assertEqual(dg.current(self.store), head)
        self.assertEqual(dg.restore(self.store, self.root / "original"), 1)

        binary = self.store / "current/cache" / key(1) / "kernel.cubin"
        binary.unlink()
        binary.write_bytes(b"corrupt")
        batch.add(self.source(2))
        with self.assertRaisesRegex(ValueError, "verification failed"):
            writer.commit(batch, skip_unchanged=True)
        self.assertEqual(dg.current(self.store), head)
        self.assertFalse((self.store / "snapshots/.building").exists())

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
            str(HERE / "publish_operator_snapshot.py"),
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

    def run_recipe(self, name, *, tier="fast_sanity", rc=0, **overrides):
        self.dg_root.mkdir(exist_ok=True)
        work = self.root / name
        work.mkdir()
        # Simulate the pinned worker image without installing PyTorch or DeepGEMM.
        venv = self.root / "venv"
        if not venv.exists():
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", venv], check=True
            )
            site = next(venv.glob("lib/python*/site-packages"))
            dist = site / "deep_gemm-1.0+test.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text("Name: deep-gemm\nVersion: 1.0+test\n")
            compiler = venv / "bin/hgcc"
            compiler.write_text('#!/bin/sh\necho "Release version ${TEST_SDK:-sdk}"\n')
            compiler.chmod(0o755)
        env = {
            **os.environ,
            "PATH": str(venv / "bin") + os.pathsep + os.environ["PATH"],
            "TMPDIR": str(work),
            "GITHUB_WORKSPACE": str(work),
            "PPU_CI_ARTIFACT_DIR": str(work),
            "PPU_CI_RECIPE_SOURCE_DIR": str(work),
            "GITHUB_EVENT_NAME": "push",
            "PPU_CI_EXTERNAL_WHEEL": "",
            "PPU_CI_DEEPGEMM_PROTECTED_SHA": "b" * 40,
            "GITHUB_REF": "refs/heads/release/test",
            "GITHUB_REF_PROTECTED": "true",
            "GITHUB_SHA": "b" * 40,
            "PPU_CI_SOURCE_SHA": "b" * 40,
            "EXPECTED_IMAGE_DIGEST": "sha256:" + "a" * 64,
            "PPU_CI_BOARD": "board",
            "RECIPE_PPU_COUNT": "1",
            "RECIPE_NNODES": "1",
            "MODEL_KEY": "test",
            "TIER": tier,
            "PPU_CI_LIGHT_PERF_CASE_IDS": "prefill decode",
            "PPU_CI_OPERATOR_CACHE_ROOT": str(self.root),
            **overrides,
        }
        result = subprocess.run(
            [
                *fixture_bash(),
                "-euc",
                """
exec 3>&1
source "$1/runner.sh"
export PPU_CI_DEEPGEMM_SEED_MODE="" deepgemm_seed_publish=""
deepgemm_prepare "$TIER" "$GITHUB_WORKSPACE/legacy"
runtime="$GITHUB_WORKSPACE/.ppu-deepgemm-runtime"
[[ ! -e "$GITHUB_WORKSPACE/.ppu-deepgemm-seed/.shared" ]]
"""
                + READ_ONLY
                + """
cat > bench.sh <<'SH'
set -eu
if [[ -n "${EXPECT_HIT:-}" ]]; then
    test -f "$(printf '%s/cache/kernel.gemm.%032x/kernel.cubin' "$DG_JIT_CACHE_DIR" "$EXPECT_HIT")"
fi
if [[ -n "${EXPECT_EMPTY:-}" ]]; then
    [[ ! -d "$DG_JIT_CACHE_DIR/cache" ]]
fi
for n in "$@"; do
    entry=$(printf '%s/cache/kernel.gemm.%032x' "$DG_JIT_CACHE_DIR" "$n")
    [[ ! -f "$entry/kernel.cubin" ]] || continue
    mkdir -p "$entry"
    echo source > "$entry/kernel.cu"
    echo "binary-$n" > "$entry/kernel.cubin"
done
SH
if [[ "$TIER" == light_perf ]]; then
    bash "$runtime/worker.sh" prefill bash bench.sh 1 3
    bash "$runtime/worker.sh" decode bash bench.sh 1 4
    echo '{"case_status":{"prefill":true,"decode":false}}' > public-candidate.json
else
    run_rank() (
        source_dir=$GITHUB_WORKSPACE
        artifact_dir=$1
        shift
        cleanup_dirs=()
        source "$runtime/worker.sh"
        deepgemm_worker_prepare
        deepgemm_worker_run -- bash bench.sh "$@"
        rm -rf -- "${cleanup_dirs[@]}"
    )
    run_rank "$PPU_CI_ARTIFACT_DIR" ${KEYS-1 2}
    export WORKER_POD_COUNT=$RECIPE_NNODES
    for ((rank=1; rank<WORKER_POD_COUNT; rank++)); do
        run_rank "$PPU_CI_ARTIFACT_DIR/ranks/rank-$rank" 1 "$((rank + 2))"
    done
fi
"""
                + WRITABLE
                + """
if [[ -n "${FINAL_EVENT:-}" ]]; then export GITHUB_EVENT_NAME="$FINAL_EVENT"; fi
if [[ -n "${FINAL_WHEEL:-}" ]]; then export PPU_CI_EXTERNAL_WHEEL="$FINAL_WHEEL"; fi
deepgemm_finalize "$2" "$PPU_CI_ARTIFACT_DIR" ""
""",
                "run",
                str(HERE),
                str(rc),
            ],
            env=env,
            cwd=work,
            capture_output=True,
            text=True,
            timeout=25,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((work / "legacy").exists())
        return (
            work
            / "deepgemm-cache-export"
            / ("" if tier == "light_perf" else "deepgemm")
        )

    def test_protected_push_bootstraps_then_exports_only_missing_keys(self):
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
        cold = self.run_recipe("cold")
        self.assertEqual({p.name for p in (cold / "cache").iterdir()}, {key(1), key(2)})
        self.assertEqual(dg.restore(store, self.root / "first"), 2)
        delta = self.run_recipe("next", KEYS="2 3")
        self.assertEqual({p.name for p in (delta / "cache").iterdir()}, {key(3)})
        self.assertEqual(dg.restore(store, self.root / "second"), 3)
        head = dg.current(store)
        self.assertFalse(self.run_recipe("replay", KEYS="1 2 3").exists())
        self.assertFalse(
            self.run_recipe(
                "pr", GITHUB_EVENT_NAME="pull_request_target", KEYS="4"
            ).exists()
        )
        self.assertEqual(dg.current(store), head)
        self.assertEqual(len(writer.revisions(store / "snapshots")), 2)

    def test_shared_light_perf_publishes_only_passing_cases(self):
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
        self.run_recipe("fast")
        delta = self.run_recipe("perf", tier="light_perf")
        for case, i in [("prefill", 3), ("decode", 4)]:
            self.assertEqual(
                {p.name for p in (delta / case / "deepgemm/cache").iterdir()}, {key(i)}
            )
        _, entries = dg.manifest(store, dg.current(store))
        self.assertEqual(set(entries), {key(1), key(2), key(3)})

    def test_nightly_uses_approved_target_instead_of_dispatcher(self):
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
        nightly = dict(
            GITHUB_EVENT_NAME="schedule",
            GITHUB_REF="refs/heads/default",
            GITHUB_SHA="a" * 40,
            GITHUB_REF_PROTECTED="false",
            PPU_CI_DEEPGEMM_PROTECTED_SHA="b" * 40,
        )
        self.run_recipe("nightly", tier="model_sanity", **nightly)
        self.assertEqual(dg.restore(store, self.root / "first"), 2)
        self.run_recipe("perf", tier="e2e_perf", RECIPE_NNODES="4", **nightly)
        _, entries = dg.manifest(store, dg.current(store))
        self.assertEqual(set(entries), {key(i) for i in range(1, 6)})
        nightly.update(GITHUB_EVENT_NAME="workflow_dispatch")
        self.run_recipe("manual-nightly", tier="model_sanity", KEYS="6", **nightly)
        self.assertEqual(dg.restore(store, self.root / "last"), 6)

    def test_corrupt_snapshot_does_not_bootstrap_over_existing_pointer(self):
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
        self.run_recipe("first")
        head = dg.current(store)
        path, _ = dg.manifest(store, head)
        (path / key(1) / "kernel.cubin").unlink()
        self.assertFalse(self.run_recipe("bad", KEYS="3").exists())
        self.assertEqual(dg.current(store), head)

    def test_shared_snapshot_write_gates(self):
        for name, overrides in [
            ("pr", dict(GITHUB_EVENT_NAME="pull_request_target")),
            ("stale_push", dict(PPU_CI_DEEPGEMM_PROTECTED_SHA="")),
            (
                "manual",
                dict(
                    GITHUB_EVENT_NAME="workflow_dispatch",
                    PPU_CI_DEEPGEMM_PROTECTED_SHA="",
                ),
            ),
            (
                "scheduler_only",
                dict(GITHUB_EVENT_NAME="schedule", PPU_CI_DEEPGEMM_PROTECTED_SHA=""),
            ),
            (
                "wrong_target",
                dict(
                    GITHUB_EVENT_NAME="schedule", PPU_CI_DEEPGEMM_PROTECTED_SHA="a" * 40
                ),
            ),
            (
                "pr_with_protected_base",
                dict(
                    GITHUB_EVENT_NAME="pull_request_target",
                    PPU_CI_DEEPGEMM_PROTECTED_SHA="b" * 40,
                ),
            ),
            ("unprotected", dict(GITHUB_REF_PROTECTED="false")),
            ("tag", dict(GITHUB_REF="refs/tags/test")),
            ("mismatch", dict(PPU_CI_SOURCE_SHA="c" * 40)),
            ("external_push", dict(PPU_CI_EXTERNAL_WHEEL="123")),
            (
                "external_nightly",
                dict(
                    GITHUB_EVENT_NAME="schedule",
                    PPU_CI_DEEPGEMM_PROTECTED_SHA="b" * 40,
                    PPU_CI_EXTERNAL_WHEEL="123",
                ),
            ),
        ]:
            with self.subTest(name=name):
                self.assertFalse(self.run_recipe(name, **overrides).exists())
        self.assertTrue(self.run_recipe("failed", rc=1).exists())
        self.assertTrue(
            self.run_recipe("changed", FINAL_EVENT="pull_request_target").exists()
        )
        self.assertTrue(self.run_recipe("changed_wheel", FINAL_WHEEL="123").exists())
        self.assertFalse((self.dg_root / "v1").exists())
        self.assertFalse(self.run_recipe("empty", KEYS="").exists())

    def test_first_use_of_new_image_reuses_compatible_build(self):
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
        self.run_recipe(
            "first",
            KEYS="1",
            PPU_CI_DEEPGEMM_SDK="stale",
            PPU_CI_DEEPGEMM_VERSION="stale",
        )
        other = "sha256:" + "f" * 64
        pr = self.run_recipe(
            "pr-new-image",
            GITHUB_EVENT_NAME="pull_request_target",
            EXPECTED_IMAGE_DIGEST=other,
            EXPECT_HIT="1",
            KEYS="1 2",
        )
        self.assertFalse(pr.exists())
        self.assertEqual(dg.restore(store, self.root / "after-pr"), 1)
        delta = self.run_recipe(
            "push-new-image",
            EXPECTED_IMAGE_DIGEST=other,
            EXPECT_HIT="1",
            KEYS="1 2",
        )
        self.assertEqual({p.name for p in (delta / "cache").iterdir()}, {key(2)})
        self.assertEqual(dg.restore(store, self.root / "after-push"), 2)

    def test_runtime_versions_are_independent(self):
        self.run_recipe("original", KEYS="1")
        self.run_recipe("new-sdk", TEST_SDK="sdk2", EXPECT_EMPTY="1", KEYS="2")
        metadata = next(
            (self.root / "venv").glob(
                "lib/python*/site-packages/deep_gemm-*.dist-info/METADATA"
            )
        )
        metadata.write_text("Name: deep-gemm\nVersion: 1.0+other\n")
        self.run_recipe("new-library", EXPECT_EMPTY="1", KEYS="3")
        for sdk, lib, i in (
            ("sdk", "1.0+test", 1),
            ("sdk2", "1.0+test", 2),
            ("sdk", "1.0+other", 3),
        ):
            store = dg.namespace(self.dg_root, sdk, lib, "board")
            self.assertEqual(set(dg.manifest(store, dg.current(store))[1]), {key(i)})

    def test_writable_store_or_unknown_build_falls_back_to_private(self):
        self.run_recipe("bootstrap", KEYS="1")
        for name, kwargs in [
            ("unsafe", dict(WRITABLE_WORKER="1")),
            ("invalid", dict(TEST_SDK="../bad")),
        ]:
            self.assertFalse(
                self.run_recipe(name, EXPECT_EMPTY="1", KEYS="2", **kwargs).exists()
            )
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
        self.assertEqual(dg.restore(store, self.root / "check"), 1)

    def test_private_jit_debris_does_not_suppress_complete_deltas(self):
        src = self.source(1)
        kernels = src / "cache"

        def add(i, binary="kernel.cubin"):
            entry = self.source(i, binary) / "cache" / key(i)
            return entry.rename(kernels / key(i))

        (add(2) / "kernel.cubin").unlink()
        with self.assertRaises(ValueError):
            writer.inspect_input(src)
        (kernels / "kernel.lock").touch()
        (kernels / "kernel.tmp").mkdir()
        (kernels / key(3)).symlink_to(kernels / key(1), target_is_directory=True)
        linked = add(4) / "kernel.cubin"
        linked.unlink()
        linked.symlink_to(kernels / key(1) / "kernel.cubin")
        (add(5) / "kernel.cubin").write_bytes(b"")
        (kernels / key(1) / "compile.lock").touch()
        add(6, "kernel.hgbin")

        baseline = self.root / "baseline"
        baseline.mkdir()
        (baseline / "CURRENT").write_text("")
        (baseline / "BUILD").write_text("sdk\nlib\n")
        delta = self.root / "delta"
        with patch.object(cache, "runtime_build", return_value="sdk\nlib\n"):
            cache.export_delta(src, delta, baseline, dg.DeepGEMM)
        self.assertEqual(set(writer.inspect_input(delta)), {key(1), key(6)})

    def test_reject_invalid_or_changed_worker_build(self):
        src = self.source(1)
        (src / "BUILD").write_text("../bad\nlib\n")
        with (
            patch.dict(os.environ, PPU_CI_BOARD="board"),
            self.assertRaises(ValueError),
        ):
            cache.publish_shared(src, self.root, "board", dg.DeepGEMM)
        base = self.root / "baseline"
        base.mkdir()
        (base / "CURRENT").write_text("")
        (base / "BUILD").write_text("sdk\nlib\n")
        with (
            patch.object(cache, "runtime_build", return_value="other\nlib\n"),
            self.assertRaises(ValueError),
        ):
            cache.export_delta(src, self.root / "export", base, dg.DeepGEMM)
        self.assertFalse((self.root / "export").exists())

    def test_recipes_share_only_the_read_only_seed(self):
        self.run_recipe("init", KEYS="1")
        store = dg.namespace(self.dg_root, "sdk", "1.0+test", "board")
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
                TMPDIR=str(work),
                RECIPE_NNODES="1",
                EXPECTED_IMAGE_DIGEST="sha256:"
                + ("a" if version != "missing" else "d") * 64,
                PATH=str(self.root / "venv/bin") + os.pathsep + os.environ["PATH"],
                MODEL_KEY="test",
                PPU_CI_BOARD="board",
                RECIPE_PPU_COUNT="1",
                PPU_CI_LIGHT_PERF_CASE_IDS="prefill decode",
                PPU_CI_OPERATOR_CACHE_ROOT=str(self.root),
                TEST_EXPECTED=version,
                TEST_SDK="new" if version == "missing" else "sdk",
                GITHUB_EVENT_NAME="pull_request_target",
                GITHUB_REF_PROTECTED="true",
                GITHUB_SHA="sha",
                PPU_CI_SOURCE_SHA="sha",
            )
            subprocess.run(
                [
                    *fixture_bash(),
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
                """
                    + READ_ONLY
                    + """
                for id in prefill decode; do
                    if [[ "$2" == light_perf ]]; then
                        read -r PPU_CI_DEEPGEMM_SEED_MODE < "$source_dir/.ppu-deepgemm-seed/$id/MODE"
                    fi
                    deepgemm_worker_prepare "$id"
                    [[ "$DG_JIT_CACHE_DIR" == "$SGLANG_DG_CACHE_DIR" && "$DG_CACHE_DIR" == "$DG_JIT_CACHE_DIR" ]]
                    file="$DG_CACHE_DIR/cache/$3/kernel.cubin"
                    if [[ "$TEST_EXPECTED" == missing ]]; then
                        [[ "$seed_mode" == shared && ! -e "$file" ]]
                    else
                        [[ "$seed_mode" == shared && "$(cat "$file")" == binary-1 ]]
                        echo private > "$file"
                    fi
                done
                rm -rf -- "${cleanup_dirs[@]}"
                """
                    + WRITABLE
                    + """
            """,
                    "bash",
                    str(HERE),
                    mode,
                    key(1),
                ],
                env=env,
                check=True,
            )
        writer.verify(*dg.manifest(store, dg.current(store)))


if __name__ == "__main__":
    unittest.main()

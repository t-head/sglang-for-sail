# SPDX-License-Identifier: Apache-2.0
"""Storage and authorization boundaries for the dedicated maintenance Pods."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import operator_snapshot as dg
import publish_operator_snapshot as publisher
import snapshot_pod as pod

HERE = Path(__file__).resolve().parent
BOARD = "ZW-M890P"
MODEL = "model-a"
SHA = "b" * 40
DIGEST = "sha256:" + "a" * 64
INVOCATION = "c" * 32


class SnapshotPodTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.cache_root = self.work / "operator_cache"
        self.root = self.cache_root / "deepgemm"
        self.plan = dict(
            root=str(self.cache_root),
            run="42-3",
            tier="model_sanity",
            source=SHA,
            eligible=True,
            operators="deepgemm",
        )
        self.matrix = {"include": [{"model": MODEL}]}

    def receipt(self, **overrides):
        tier = self.plan["tier"]
        evidence = self.work / f"{tier}-{MODEL}-3/recipe.json"
        evidence.parent.mkdir(exist_ok=True)
        row = dict(
            model=MODEL,
            source_sha=SHA,
            tier=tier,
            runtime_image="@" + DIGEST,
            outcome="pass",
            cache_invocation=INVOCATION,
        )
        row.update(overrides)
        evidence.write_text(json.dumps(row))
        return pod.approved(self.plan, self.matrix, self.work)

    def test_cpu_without_store_plans_private_mount_and_does_not_write(self):
        env = dict(
            os.environ,
            TIER="model_sanity",
            GITHUB_EVENT_NAME="workflow_dispatch",
            GITHUB_RUN_ID="42",
            GITHUB_RUN_ATTEMPT="3",
            GITHUB_WORKSPACE=str(self.work),
            PPU_CI_BOARD=BOARD,
            MODEL_KEY=MODEL,
            RECIPE_NNODES="1",
            RECIPE_PPU_COUNT="2",
            EXPECTED_IMAGE_DIGEST=DIGEST,
            PPU_CI_SOURCE_SHA=SHA,
            PPU_CI_DEEPGEMM_PROTECTED_SHA=SHA,
            PPU_CI_DEEPGEMM_PODS="true",
            PPU_CI_OPERATOR_CACHE_ROOT=str(self.cache_root),
        )
        check = """
exec 3>&1
source "$1/runner.sh"
deepgemm_prepare "$TIER" "$GITHUB_WORKSPACE/legacy"
echo "$PPU_CI_DEEPGEMM_SEED_MODE"
echo "$INPUT_HOST_VOLUMES"
deepgemm_finalize 0 "$GITHUB_WORKSPACE" ""
"""
        for event, expected in [
            ("workflow_dispatch", "shared_update"),
            ("pull_request_target", "shared"),
        ]:
            ws = self.work / event
            ws.mkdir()
            result = subprocess.run(
                ["bash", "-euc", check, "test", HERE],
                env={**env, "GITHUB_EVENT_NAME": event, "GITHUB_WORKSPACE": str(ws)},
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(
                result.stdout.splitlines(),
                [
                    expected,
                    f"{self.root}/.ci-runs/42-3/model_sanity/{BOARD}/{MODEL}:/recipe-jit/deepgemm:rw",
                ],
            )
            self.assertEqual(
                (ws / ".ppu-deepgemm-seed/ROOT").read_text().strip(),
                str(self.cache_root),
            )
            self.assertTrue((ws / ".ppu-deepgemm-seed/POD").is_file())
            launch = ws / ".ppu-deepgemm-seed/INVOCATION"
            if expected == "shared_update":
                self.assertRegex(launch.read_text().strip(), r"^[0-9a-f]{32}$")
            else:
                self.assertFalse(launch.exists())
            self.assertEqual(
                (ws / ".ppu-deepgemm-seed/IMAGE").read_text().strip(), DIGEST
            )
            self.assertFalse(self.root.exists())

    def test_only_trusted_source_may_request_a_writer(self):
        env = dict(
            GITHUB_EVENT_NAME="push",
            GITHUB_REF="refs/heads/release/test",
            GITHUB_REF_PROTECTED="true",
            GITHUB_SHA=SHA,
            PPU_CI_SOURCE_SHA=SHA,
        )
        self.assertFalse(pod.eligible(env))
        env["PPU_CI_DEEPGEMM_PROTECTED_SHA"] = SHA
        self.assertTrue(pod.eligible(env))
        for override in (
            dict(PPU_CI_DEEPGEMM_PROTECTED_SHA="c" * 40),
            dict(GITHUB_REF_PROTECTED="false"),
            dict(GITHUB_SHA="c" * 40),
            dict(GITHUB_REF="refs/tags/test"),
            dict(GITHUB_EVENT_NAME="pull_request_target"),
            dict(PPU_CI_EXTERNAL_WHEEL="999"),
        ):
            self.assertFalse(pod.eligible({**env, **override}))
        for event in ("schedule", "workflow_dispatch"):
            env.update(GITHUB_EVENT_NAME=event, PPU_CI_DEEPGEMM_PROTECTED_SHA="")
            self.assertFalse(pod.eligible(env))
            self.assertTrue(pod.eligible(dict(env, PPU_CI_DEEPGEMM_PROTECTED_SHA=SHA)))

    def test_checked_evidence_is_bound_to_this_run_and_rank(self):
        self.assertFalse(pod.approved(self.plan, self.matrix, self.work))
        for row in (
            dict(source_sha="c" * 40),
            dict(outcome="fail"),
            dict(tier="fast_sanity"),
            dict(board="OAM-810E"),
            dict(runtime_image="latest"),
            dict(cache_invocation=""),
            dict(cache_invocation=None),
            dict(cache_invocation="../invalid"),
            dict(model="another"),
        ):
            self.assertFalse(self.receipt(**row))
        self.matrix["include"][0]["nnodes"] = 2
        self.assertEqual(
            self.receipt(),
            [(BOARD, MODEL, i, "", INVOCATION, DIGEST) for i in range(2)],
        )
        self.plan["run"] = "42-4"
        self.assertFalse(pod.approved(self.plan, self.matrix, self.work))

    def test_light_perf_only_selects_approved_successes(self):
        self.plan["tier"] = "light_perf"
        self.matrix["include"][0]["light_perf_case_ids"] = "prefill decode"
        self.assertEqual(
            self.receipt(case_status={"prefill": True, "decode": False, "other": True}),
            [(BOARD, MODEL, 0, "prefill", INVOCATION, DIGEST)],
        )

    def test_publication_and_cleanup_are_bounded(self):
        self.plan["cases"] = self.receipt()
        base = self.root / ".ci-runs/42-3/model_sanity"
        export = base / BOARD / MODEL / f"exports/{INVOCATION}/rank-0/deepgemm"
        key = "kernel.gemm." + "1" * 32
        for folder in (
            export,
            base / BOARD / f"unapproved/exports/{INVOCATION}/rank-0/deepgemm",
        ):
            entry = folder / "cache" / key
            entry.mkdir(parents=True)
            (folder / "BUILD").write_text("sdk\nlib+1\n")
            (entry / "kernel.cu").write_text("source")
            (entry / "kernel.cubin").write_bytes(b"binary")
        (self.root / "v1").mkdir()
        with self.assertRaises(ValueError):
            pod.publish(self.plan)
        real_access = os.access

        def access(path, mode):
            if mode == os.W_OK:
                return Path(path) == self.root / "v1"
            return real_access(path, mode)

        with (
            patch.object(os, "access", side_effect=access),
            patch.object(
                publisher, "inspect_input", wraps=publisher.inspect_input
            ) as inspected,
        ):
            pod.publish(self.plan)
            inspected.assert_called_once_with(export, dg.DeepGEMM)
        store = dg.namespace(self.root, "sdk", "lib+1", BOARD)
        rev = dg.current(store)
        retained = base.parent / "fast_sanity"
        retained.mkdir()
        other = self.root / ".ci-runs/42-4/model_sanity"
        other.mkdir(parents=True)
        for _ in range(2):
            pod.clean_tier(
                self.root / ".ci-runs",
                pod.run_path(str(self.cache_root), "42-3", "model_sanity"),
            )
        self.assertFalse(base.exists())
        self.assertTrue(retained.exists() and other.exists())
        self.assertEqual(dg.current(store), rev)
        self.assertEqual(dg.restore(store, self.work / "fresh"), 1)

    def test_repeated_launch_only_publishes_the_approved_invocation(self):
        self.plan["cases"] = self.receipt()
        exports = self.root / ".ci-runs/42-3/model_sanity" / BOARD / MODEL / "exports"
        store = dg.namespace(self.root, "sdk", "lib", BOARD)
        old = "a" * 32

        def export(invocation):
            slot = exports / invocation / "rank-0"
            delta = slot / "deepgemm"
            entry = delta / "cache" / f"kernel.gemm.{invocation}"
            entry.mkdir(parents=True)
            (delta / "BUILD").write_text("sdk\nlib\n")
            (entry / "kernel.cu").write_text("source")
            (entry / "kernel.cubin").write_bytes(b"compiled")
            return slot

        export(old)
        with patch.object(os, "access", side_effect=lambda p, m: p == self.root / "v1"):
            # The new, passing invocation may have no delta at all.
            pod.publish(self.plan)
            self.assertFalse(store.exists())
            slot = export(INVOCATION)
            pod.publish(self.plan)
            self.assertEqual(
                set(dg.restore_entries(store, self.work / "hot")),
                {f"kernel.gemm.{INVOCATION}"},
            )
            # If two workers use one receipt, neither may nominate a binary.
            (slot / ".duplicate").mkdir()
            with patch.object(publisher, "inspect_input") as inspect:
                pod.publish(self.plan)
                inspect.assert_not_called()

    def test_no_exports_start_no_writers(self):
        self.plan["cases"] = self.receipt()
        with (
            patch.object(os, "access", side_effect=lambda p, m: p == self.root / "v1"),
            patch.object(pod, "ThreadPoolExecutor") as pool,
            patch.object(publisher, "writer") as lock,
        ):
            pod.publish(self.plan)
        pool.assert_not_called()
        lock.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_cleanup_rejects_symlinks_and_invalid_attempts(self):
        for root in ("", "/", "relative", "/store/../other", "/tmp//x", "/a:b", "/a,b"):
            with self.subTest(root=root), self.assertRaises(ValueError):
                pod.run_path(root, "42-3", "model_sanity")
        for run in ("../42-1", "42-3/..", "42-0"):
            with self.assertRaises(ValueError):
                pod.run_path(str(self.cache_root), run, "model_sanity")
        link = self.root / ".ci-runs/42-3/model_sanity"
        link.parent.mkdir(parents=True)
        link.symlink_to(self.work)
        with self.assertRaises(ValueError):
            pod.clean_tier(
                self.root / ".ci-runs",
                pod.run_path(str(self.cache_root), "42-3", "model_sanity"),
            )
        self.assertTrue(self.work.is_dir())

    def test_five_private_mounts_and_scoped_cleanup(self):
        names = list(dg.OPERATORS)
        self.plan["operators"] = ",".join(names)
        mounts = pod.worker_mounts(self.plan, BOARD, MODEL).split(",")
        scratch = self.work / "cleanup"
        expected = []
        for name in names:
            folder = self.cache_root / name / ".ci-runs"
            path = folder / "42-3/model_sanity" / BOARD / MODEL
            expected.append(f"{path}:/recipe-jit/{name}:rw")
            if name == "flashinfer":
                expected.append(f"{path}/offline:/tmp/axmerged:rw")
            for scope in ("42-3/model_sanity", "42-3/light_perf", "42-2/model_sanity"):
                (scratch / name / scope / "residue").mkdir(parents=True)
        self.assertEqual(mounts, expected)
        self.assertNotIn(
            "/tmp/axmerged", pod.worker_mounts(self.plan, "OAM-810E", MODEL)
        )
        self.assertFalse(self.cache_root.exists())
        for _ in range(2):
            pod.clean(self.plan, scratch)
        for name in names:
            self.assertFalse((scratch / name / "42-3/model_sanity").exists())
            self.assertTrue((scratch / name / "42-3/light_perf/residue").is_dir())
            self.assertTrue((scratch / name / "42-2/model_sanity/residue").is_dir())

    def test_cleanup_reports_all_failures_after_cleaning_other_operators(self):
        self.plan["operators"] = ",".join(dg.OPERATORS)
        scratch = self.work / "cleanup"
        paths = {name: scratch / name / "42-3/model_sanity" for name in dg.OPERATORS}
        for name, path in paths.items():
            path.parent.mkdir(parents=True)
            if name == "deepgemm":
                path.symlink_to(self.work)
            else:
                path.mkdir()
        clean_tier = pod.clean_tier

        def deny_rtc(mount, base):
            if mount.name == "rtc":
                raise PermissionError("private mount details")
            clean_tier(mount, base)

        with (
            patch.object(pod, "clean_tier", side_effect=deny_rtc),
            self.assertRaises(ValueError) as error,
        ):
            pod.clean(self.plan, scratch)
        self.assertEqual(
            str(error.exception),
            "operator cache cleanup failed: deepgemm (ValueError), rtc (PermissionError)",
        )
        self.assertTrue(paths["deepgemm"].is_symlink())
        self.assertTrue(paths["rtc"].is_dir())
        for name in ("triton", "flashinfer", "tilelang"):
            self.assertFalse(paths[name].exists())

    def test_maintenance_mounts_are_disjoint(self):
        names = list(dg.OPERATORS)
        env = dict(
            TIER="fast_sanity",
            GITHUB_RUN_ID="42",
            GITHUB_RUN_ATTEMPT="3",
            GITHUB_EVENT_NAME="pull_request_target",
            PPU_CI_SOURCE_SHA=SHA,
            PPU_CI_OPERATOR_CACHE_ROOT=str(self.cache_root),
            PPU_CI_OPERATOR_CACHES=",".join(names),
        )
        with (
            patch.dict(os.environ, env),
            patch.object(pod, "PLAN", self.work / "plan"),
            patch.object(pod, "outputs") as output,
        ):
            pod.setup()
        fields = output.call_args.kwargs
        self.assertEqual(
            fields["cleanup_mount"].split(","),
            [f"{self.cache_root}/{n}/.ci-runs:/dg-ci-runs/{n}:rw" for n in names],
        )
        self.assertEqual(
            fields["publish_mount"].split(","),
            [f"{self.cache_root}/{n}/v1:{self.cache_root}/{n}/v1:rw" for n in names],
        )
        self.assertFalse(self.cache_root.exists())

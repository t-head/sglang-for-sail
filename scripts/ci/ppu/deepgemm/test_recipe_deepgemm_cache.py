# SPDX-License-Identifier: Apache-2.0
"""Exercise the private PPU cache protocol without requiring an accelerator."""

import json
import os
import shutil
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

    def nas_component(self):
        # Run the isolated CLI against a temporary NAS, even on a real runner.
        component = self.root / "component"
        shutil.copytree(Path(__file__).resolve().parent, component)
        dispatch = component / "recipe_deepgemm_dispatch.py"
        source = dispatch.read_text()
        self.assertEqual(branches.DEEPGEMM_CACHE_ROOT, Path("/nas_aisw/sglang_ci"))
        root = str(branches.DEEPGEMM_CACHE_ROOT)
        self.assertIn(root, source)
        dispatch.write_text(source.replace(root, str(self.shared)))
        return component

    def test_nas_requires_a_private_canonical_snapshot_directory(self):
        with patch.object(branches, "DEEPGEMM_CACHE_ROOT", self.shared):
            self.shared.symlink_to(self.root)
            with self.assertRaises(ValueError):
                branches.cache_directory()
            self.shared.unlink()
            cache = branches.cache_directory()
            self.assertEqual(cache, self.shared / ".deepgemm-seeds-v2")
            cache.chmod(0o755)
            with self.assertRaises(ValueError):
                branches.cache_directory()
            cache.rmdir()
            cache.symlink_to(self.root)
            with self.assertRaises(ValueError):
                branches.cache_directory()

    def test_fast_sanity_restores_and_publishes_on_nas_only(self):
        component = self.nas_component()
        scratch = self.root / "scratch"
        workspace = self.root / "workspace"
        workspace.mkdir()
        ref = "refs/heads/release/test"
        case = (
            branches.branch_dir(Path("protected/branches"), ref)
            / ("a" * 64)
            / "ZW-M890P/8/model"
        )
        old = scratch / ".deepgemm-seeds-v2" / case
        kernel(old, "old")
        with patch.object(branches, "DEEPGEMM_CACHE_ROOT", self.shared):
            shared = branches.cache_directory() / case
        kernel(shared, "keep")
        export = workspace / "deepgemm-cache-export"
        kernel(export, "new")
        (export / "USED").write_text('["kernel.keep", "kernel.new"]')
        env = {
            **os.environ,
            "PATH": os.pathsep.join(
                [str(Path(sys.executable).parent), os.environ["PATH"]]
            ),
            "GITHUB_WORKSPACE": str(workspace),
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_REF": ref,
            "GITHUB_REF_PROTECTED": "true",
            "GITHUB_SHA": "b" * 40,
            "PPU_CI_SOURCE_SHA": "b" * 40,
            "PPU_CI_K8S_CONFIG_SHA256": "c" * 64,
            "EXPECTED_IMAGE_DIGEST": "sha256:" + "a" * 64,
            "PPU_CI_BOARD": "ZW-M890P",
            "RECIPE_PPU_COUNT": "8",
            "RECIPE_NNODES": "1",
            "MODEL_KEY": "model",
            "TIER": "fast_sanity",
        }
        subprocess.run(
            [
                "bash",
                "-euc",
                """
exec 3>&1
source "$1/runner.sh"
deepgemm_prepare fast_sanity "$2"
[[ "$PPU_CI_DEEPGEMM_SEED_MODE" == refresh ]]
deepgemm_finalize 0 "$GITHUB_WORKSPACE" ""

# A manual run first reads the protected snapshot and publishes to its own scope.
export GITHUB_EVENT_NAME=workflow_dispatch GITHUB_WORKSPACE="$GITHUB_WORKSPACE/manual"
mkdir "$GITHUB_WORKSPACE"
deepgemm_prepare fast_sanity "$2"
[[ "$PPU_CI_DEEPGEMM_SEED_MODE" == refresh ]]
[[ "$deepgemm_seed_publish" == "$3/.deepgemm-seeds-v2/dispatch/"* ]]
""",
                "run",
                component,
                scratch,
                self.shared,
            ],
            env=env,
            check=True,
        )
        self.assertEqual(dg.keys(workspace / ".ppu-deepgemm-seed"), {"kernel.keep"})
        self.assertEqual(dg.snapshot(shared), {"kernel.keep", "kernel.new"})
        self.assertEqual(
            dg.keys(workspace / "manual/.ppu-deepgemm-seed"), dg.snapshot(shared)
        )
        self.assertEqual(dg.keys(old), {"kernel.old"})

    def test_protected_scope_uses_approved_target_for_prs(self):
        protected = Path("protected/branches")
        with patch.dict(
            os.environ,
            {"GITHUB_EVENT_NAME": "pull_request_target", "GITHUB_BASE_REF": "parent"},
            clear=True,
        ):
            self.assertEqual(
                branches.protected_scope(),
                branches.branch_dir(protected, "refs/heads/parent"),
            )
            os.environ["PPU_CI_PR_TARGET_BRANCH"] = "release/test"
            self.assertEqual(
                branches.protected_scope(),
                branches.branch_dir(protected, "refs/heads/release/test"),
            )
            os.environ["PPU_CI_PR_TARGET_BRANCH"] = ""
            self.assertIsNone(branches.protected_scope())

    def test_runner_skips_occupied_reserved_paths(self):
        runner = Path(__file__).resolve().with_name("runner.sh")
        for name in (".ppu-deepgemm-seed", ".ppu-deepgemm-runtime"):
            for kind in ("file", "directory", "dangling"):
                with self.subTest(name=name, kind=kind):
                    workspace = self.root / (name + "-" + kind)
                    workspace.mkdir()
                    path = workspace / name
                    if kind == "file":
                        path.touch()
                    elif kind == "directory":
                        path.mkdir()
                    else:
                        path.symlink_to(workspace / "missing")
                    for tier in ("fast_sanity", "light_perf"):
                        subprocess.run(
                            [
                                "bash",
                                "-euc",
                                """
exec 3>&1
source "$1"
PPU_CI_DEEPGEMM_SEED_MODE="" deepgemm_seed_publish=""
if deepgemm_prepare "$2" "$3"; then
    [[ -z "$PPU_CI_DEEPGEMM_SEED_MODE" && -z "$deepgemm_seed_publish" ]]
else
    exit 1
fi
""",
                                "test",
                                runner,
                                tier,
                                self.shared,
                            ],
                            env={
                                **os.environ,
                                "GITHUB_WORKSPACE": str(workspace),
                                "GITHUB_EVENT_NAME": "push",
                                "GITHUB_REF": "refs/heads/release/test",
                                "GITHUB_REF_PROTECTED": "true",
                                "GITHUB_SHA": "b" * 40,
                                "PPU_CI_SOURCE_SHA": "b" * 40,
                                "EXPECTED_IMAGE_DIGEST": "sha256:" + "a" * 64,
                                "RECIPE_NNODES": "1",
                                "RECIPE_PPU_COUNT": "1",
                                "PPU_CI_BOARD": "OAM-810E",
                                "MODEL_KEY": "test",
                                "PPU_CI_LIGHT_PERF_CASE_IDS": "prefill",
                            },
                            check=True,
                        )
                    self.assertEqual(list(workspace.iterdir()), [path])
                    if kind == "directory":
                        self.assertEqual(list(path.iterdir()), [])
                    self.assertFalse(self.shared.exists())

    def test_fast_sanity_cold_cache_and_recipe_exit_status(self):
        worker = Path(__file__).resolve().with_name("worker.sh")
        for status in (0, 17):
            with self.subTest(status=status):
                artifacts = self.root / str(status)
                result = subprocess.run(
                    [
                        "bash",
                        "-euc",
                        """
source "$1"
source_dir=$PWD artifact_dir=$2 cleanup_dirs=()
trap 'rm -rf -- "${cleanup_dirs[@]}"' EXIT
deepgemm_worker_prepare
[[ -d "$DG_JIT_CACHE_DIR" ]]
if deepgemm_worker_run -- bash -c '
    cd "$DG_JIT_CACHE_DIR" && mkdir -p cache/kernel.new &&
    echo src > cache/kernel.new/kernel.cu && echo bin > cache/kernel.new/kernel.cubin || exit 1
    exit "$1"
' test "$3"; then exit 0; else exit $?; fi
""",
                        "test",
                        worker,
                        artifacts,
                        str(status),
                    ],
                    cwd=self.root,
                    env={
                        **os.environ,
                        "TMPDIR": str(self.root),
                        "PPU_CI_DEEPGEMM_SEED_MODE": "record",
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    result.returncode, status, result.stdout + result.stderr
                )
                if status:
                    self.assertFalse(artifacts.exists())
                elif sys.platform == "linux":
                    export = artifacts / "deepgemm-cache-export"
                    self.assertEqual(dg.read_keys(export / "USED"), {"kernel.new"})
                    self.assertEqual(dg.keys(export), {"kernel.new"})
                self.assertFalse(list(self.root.glob("sglang-recipe-deepgemm.*")))

    def test_light_perf_failed_restore_runs_benchmark_and_cleans_up(self):
        worker = Path(__file__).resolve().with_name("worker.sh")
        stage = self.root / ".ppu-deepgemm-seed/prefill"
        stage.mkdir(parents=True)
        (stage / "MODE").write_text("refresh\n")
        (stage / "CURRENT").write_text("kernel.missing\n")
        for inherited in (False, True):
            with self.subTest(inherited=inherited):
                marker = self.root / str(inherited)
                fallback = self.root / "fallback"
                env = {
                    **os.environ,
                    "TMPDIR": str(self.root),
                    "PPU_CI_RECIPE_SOURCE_DIR": str(self.root),
                    "PPU_CI_ARTIFACT_DIR": str(self.root),
                }
                if inherited:
                    env["DG_JIT_CACHE_DIR"] = str(fallback)
                else:
                    env.pop("DG_JIT_CACHE_DIR", None)
                result = subprocess.run(
                    [
                        "bash",
                        worker,
                        "prefill",
                        "bash",
                        "-euc",
                        """
[[ -z "${PPU_CI_DEEPGEMM_HITS:-}" && "${DG_JIT_CACHE_DIR:-}" == "$2" ]]
[[ -z "$2" || -d "$2" ]]
touch "$1"
exit 19
""",
                        "test",
                        marker,
                        str(fallback) if inherited else "",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 19, result.stdout + result.stderr)
                self.assertTrue(marker.exists())
                self.assertFalse((self.root / "deepgemm-cache-export").exists())
                self.assertFalse(list(self.root.glob("sglang-recipe-deepgemm.*")))

    def test_worker_hook_runs_recipe_with_private_cache(self):
        source = self.root / "source"
        executor = source / "scripts/ci/ppu"
        executor.mkdir(parents=True)
        staged = source / ".ppu-deepgemm-seed"
        for name in ("used", "unused"):
            kernel(staged, name)
        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        (executor / "recipe_runner.py").write_text(
            """import os
import sys
from pathlib import Path
cache = Path(os.environ["DG_JIT_CACHE_DIR"])
assert os.environ["DG_CACHE_DIR"] == str(cache)
assert os.environ["SGLANG_DG_CACHE_DIR"] == str(cache)
assert sys.argv[1:] == ["test-policy", "fast_sanity"]
assert (cache / "cache/kernel.used/kernel.cubin").read_bytes() == b"binary"
compiled = cache / "cache/kernel.new"
compiled.mkdir()
(compiled / "kernel.cu").write_text("new")
(compiled / "kernel.cubin").write_bytes(b"compiled")
"""
        )
        result = subprocess.run(
            [
                "bash",
                "-euc",
                """
source_dir=$PWD
artifact_dir=$1
cleanup_dirs=()
trap 'for dir in "${cleanup_dirs[@]}"; do rm -r -- "$dir"; done' EXIT
source "$2"
deepgemm_worker_prepare
deepgemm_worker_run test-policy fast_sanity
""",
                "test-worker",
                str(artifacts),
                str(Path(__file__).with_name("worker.sh").resolve()),
            ],
            cwd=source,
            env={
                **os.environ,
                "TMPDIR": str(self.root),
                "PATH": os.pathsep.join(
                    [str(Path(sys.executable).parent), os.environ["PATH"]]
                ),
                "PPU_CI_DEEPGEMM_SEED_MODE": (
                    "refresh" if sys.platform == "linux" else "restore"
                ),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        export = artifacts / "deepgemm-cache-export"
        self.assertEqual(dg.keys(staged), {"kernel.used", "kernel.unused"})
        self.assertFalse(list(self.root.glob("sglang-recipe-deepgemm.*")))
        if sys.platform == "linux":
            self.assertEqual(
                dg.read_keys(export / "USED"), {"kernel.used", "kernel.new"}
            )
            self.assertEqual(dg.keys(export), {"kernel.new"})
        else:
            self.assertFalse(export.exists())

    def test_light_perf_cases_record_restore_and_publish_independently(self):
        component = self.nas_component()
        self.shared.mkdir()
        (self.shared / ".deepgemm-seeds-v2").mkdir(mode=0o700)
        ref = "refs/heads/release/test"
        scope = branches.branch_dir(
            self.shared / ".deepgemm-seeds-v2/protected/branches", ref
        )
        model = Path("a" * 64) / "OAM-810E/1/qwen3.8-27b-810e"
        fast, perf = scope / model, scope / "light_perf" / model
        kernel(fast, "fast")
        benchmark = self.root / "bench.py"
        benchmark.write_text(
            """import os, sys
from pathlib import Path
case, expected_mode = sys.argv[1:]
assert os.environ["PPU_CI_DEEPGEMM_SEED_MODE"] == expected_mode
cache = Path(os.environ["DG_JIT_CACHE_DIR"])
assert os.environ["DG_CACHE_DIR"] == os.environ["SGLANG_DG_CACHE_DIR"] == str(cache)
entry = cache / "cache" / ("kernel." + case)
if expected_mode == "refresh":
    assert set((cache / "cache").iterdir()) == {entry}
    assert (entry / "kernel.cubin").read_bytes() == b"compiled"
else:
    assert not list((cache / "cache").glob("kernel.*"))
    entry.mkdir(parents=True)
    (entry / "kernel.cu").write_text(case)
    (entry / "kernel.cubin").write_bytes(b"compiled")
if case == os.environ.get("INCOMPLETE_CASE"):
    Path(os.environ["PPU_CI_DEEPGEMM_INCOMPLETE"]).touch()
"""
        )

        def run(job, case_modes, *, status=0, evidence=None, incomplete=""):
            workspace = self.root / job
            workspace.mkdir()
            passed = dict.fromkeys(case_modes, True) if evidence is None else evidence
            (workspace / "public-candidate.json").write_text(
                json.dumps({"case_status": passed})
            )
            env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    [str(Path(sys.executable).parent), os.environ["PATH"]]
                ),
                "TMPDIR": str(self.root),
                "GITHUB_WORKSPACE": str(workspace),
                "PPU_CI_RECIPE_SOURCE_DIR": str(workspace),
                "PPU_CI_ARTIFACT_DIR": str(workspace),
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": ref,
                "GITHUB_REF_PROTECTED": "true",
                "GITHUB_SHA": "b" * 40,
                "PPU_CI_SOURCE_SHA": "b" * 40,
                "PPU_CI_K8S_CONFIG_SHA256": "c" * 64,
                "EXPECTED_IMAGE_DIGEST": "sha256:" + "a" * 64,
                "PPU_CI_BOARD": "OAM-810E",
                "RECIPE_PPU_COUNT": "1",
                "RECIPE_NNODES": "1",
                "MODEL_KEY": "qwen3.8-27b-810e",
                "TIER": "light_perf",
                "PPU_CI_LIGHT_PERF_CASE_IDS": " ".join(case_modes),
                "INCOMPLETE_CASE": incomplete,
            }
            result = subprocess.run(
                [
                    "bash",
                    "-euc",
                    """
exec 3>&1
source "$1/runner.sh"
export PPU_CI_DEEPGEMM_SEED_MODE="" deepgemm_seed_publish=""
deepgemm_prepare light_perf "$2"
[[ "$PPU_CI_DEEPGEMM_SEED_MODE" == per_case ]]
bench=$3; rc=$4; shift 4
for id in $PPU_CI_LIGHT_PERF_CASE_IDS; do
    bash "$GITHUB_WORKSPACE/.ppu-deepgemm-runtime/worker.sh" "$id" python3 "$bench" "$id" "$1"
    shift
done
deepgemm_finalize "$rc" "$PPU_CI_ARTIFACT_DIR" ""
""",
                    "run",
                    str(component),
                    str(self.root / "scratch"),
                    str(benchmark),
                    str(status),
                    *case_modes.values(),
                ],
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return workspace

        run("failed", {"prefill": "record", "decode": "record"}, status=1)
        self.assertFalse(perf.exists())
        run(
            "cold",
            {"prefill": "record", "decode": "record"},
            evidence={"prefill": True},
        )
        self.assertFalse((perf / "decode").exists())
        if sys.platform != "linux":
            self.assertFalse(perf.exists())  # No inotify trace on macOS.
            kernel(perf / "prefill", "prefill", b"compiled")
        run("mixed", {"prefill": "refresh", "decode": "record"})
        if sys.platform != "linux":
            kernel(perf / "decode", "decode", b"compiled")
        run("hot", {"prefill": "refresh", "decode": "refresh"})
        partial = run(
            "partial", {"prefill": "refresh", "decode": "refresh"}, incomplete="decode"
        )
        self.assertFalse((partial / "deepgemm-cache-export/decode").exists())
        if sys.platform == "linux":
            self.assertTrue((partial / "deepgemm-cache-export/prefill/USED").is_file())
        for case_id in ("prefill", "decode"):
            self.assertEqual(dg.snapshot(perf / case_id), {"kernel." + case_id})
        self.assertEqual(dg.keys(fast), {"kernel.fast"})
        self.assertFalse(list(self.root.glob("sglang-recipe-deepgemm.*")))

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

    def test_late_dispatch_cannot_recreate_deleted_branch_cache(self):
        dispatch = self.root / ".deepgemm-seeds-v2/dispatch"
        ref = "refs/heads/topic/one"
        branch = branches.branch_dir(dispatch, ref)
        target = branch / "image/board/8/model"
        incoming = self.root / "incoming"
        kernel(incoming, "a")
        (incoming / "USED").write_text('["kernel.a"]')
        with (
            patch.object(branches, "branch_head", return_value=None),
            patch.dict(
                os.environ,
                GITHUB_EVENT_NAME="workflow_dispatch",
                GITHUB_REF=ref,
                GITHUB_SHA="a" * 40,
                PPU_CI_SOURCE_SHA="a" * 40,
            ),
        ):
            with self.assertRaises(ValueError):
                dg.publish(incoming, target)
        self.assertFalse(branch.exists())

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

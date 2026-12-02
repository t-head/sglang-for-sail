# SPDX-License-Identifier: Apache-2.0

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from recipe_publish import validate  # noqa: E402
from recipe_report import main as report_recipe  # noqa: E402
from recipe_retention import retain  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
POD_SCRIPT = REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh"


def _write_exec(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o700)


def _init_git_repo(repo_dir: Path) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, env=env, check=True, timeout=10)
    (repo_dir / "README.md").write_text("test\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "README.md"], cwd=repo_dir, env=env, check=True, timeout=10
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"],
        cwd=repo_dir,
        env=env,
        check=True,
        timeout=10,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, timeout=10
    ).strip()


def _install_shims(bin_dir: Path) -> None:
    stat_shim = """#!{py}
import os, stat, sys
args = [a for a in sys.argv[1:] if a != "--"]
fmt = None
paths = []
i = 0
while i < len(args):
    if args[i] == "-c" and i + 1 < len(args):
        fmt = args[i + 1]
        i += 2
    else:
        paths.append(args[i])
        i += 1
target = paths[0]
st = os.lstat(target)
if fmt == "%a":
    print(f"{{stat.S_IMODE(st.st_mode):o}}")
elif fmt == "%u":
    fake_uid = os.environ.get("SHIM_ARTIFACT_OWNER_UID")
    if fake_uid and os.path.realpath(target) == os.path.realpath(os.environ["SHIM_ARTIFACT_ROOT"]):
        print(fake_uid)
    else:
        print(st.st_uid)
else:
    raise SystemExit(2)
""".format(py=sys.executable)
    chown_shim = """#!{py}
import os, sys
with open(os.environ["SHIM_CHOWN_LOG"], "a", encoding="utf-8") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
""".format(py=sys.executable)
    _write_exec(bin_dir / "stat", stat_shim)
    _write_exec(bin_dir / "chown", chown_shim)
    py_link = bin_dir / "python3"
    if not py_link.exists():
        py_link.symlink_to(sys.executable)


def _wait_for_file(path: Path, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {path}")


def _wait_pid_dead(pid: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(f"process {pid} still alive after {timeout_s}s")


def _restore_tree_perms(root: Path) -> None:
    if not root.exists():
        return
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        for name in dirnames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                try:
                    os.chmod(p, 0o700)
                except OSError:
                    pass
        for name in filenames:
            p = Path(dirpath) / name
            if not p.is_symlink():
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass


class PodSignalAndRetentionTest(unittest.TestCase):
    def _prepare_pod_sandbox(
        self,
        root: Path,
        container_script: str,
        *,
        nnodes: int = 1,
        grace_s: int = 2,
    ) -> tuple[Path, Path, Path, dict[str, str]]:
        workspace = root / "workspace"
        workspace.mkdir()
        sha = _init_git_repo(workspace)
        scripts_dir = workspace / "scripts/ci/ppu"
        scripts_dir.mkdir(parents=True)
        (workspace / "test/ppu/policy/models").mkdir(parents=True)
        (workspace / "test/ppu/policy/models/glm-5.3.yaml").write_text(
            "model: glm-5.3\n", encoding="utf-8"
        )
        _write_exec(
            scripts_dir / "recipe_bundle.py",
            f"import sys\nif sys.argv[1] == 'checkout-digest':\n    print('{'a' * 64}')\n",
        )
        _write_exec(scripts_dir / "recipe_container.sh", container_script)
        if nnodes > 1:
            _write_exec(
                scripts_dir / "recipe_multinode_rendezvous.sh",
                "#!/usr/bin/env bash\nprintf '127.0.0.1:29500\\n'\n",
            )
            _write_exec(
                scripts_dir / "recipe_multinode_gid_index.sh",
                "#!/usr/bin/env bash\nprintf '3\\n'\n",
            )
            _write_exec(
                scripts_dir / "recipe_multinode_gloo_iface.sh",
                "#!/usr/bin/env bash\nprintf 'eth0\\n'\n",
            )
        hf_cache = root / "hf"
        (hf_cache / "hub").mkdir(parents=True)
        jit_dir = root / "jit"
        jit_dir.mkdir()
        artifacts = root / "artifacts"
        artifacts.mkdir(mode=0o700)
        artifacts.chmod(0o700)
        bin_dir = root / "bin"
        _install_shims(bin_dir)
        chown_log = root / "chown.log"

        pod_copy = root / "run_recipe_pod_test.sh"
        pod_text = (
            POD_SCRIPT.read_text(encoding="utf-8")
            .replace("/workspace/source", str(workspace))
            .replace("/recipe-jit", str(jit_dir))
        )
        _write_exec(pod_copy, pod_text)

        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TIER": "fast_sanity",
            "MODEL_KEY": "glm-5.3",
            "RECIPE_PPU_COUNT": "8",
            "RECIPE_NNODES": str(nnodes),
            "NODE_RANK": "0",
            "PPU_CI_SOURCE_SHA": sha,
            "PPU_CI_SKIP_WHEEL_INSTALL": "true",
            "PPU_CI_RECIPE_TREE_SHA256": "a" * 64,
            "PPU_CI_RECIPE_IMAGE_KEY": "b" * 64,
            "PPU_CI_HF_CACHE_ROOT": str(hf_cache),
            "PPU_CI_WORKER_ARTIFACT_DIR": str(artifacts),
            "PPU_CI_POD_STOP_GRACE_SECONDS": str(grace_s),
            "SHIM_ARTIFACT_ROOT": str(artifacts),
            "SHIM_ARTIFACT_OWNER_UID": str(os.getuid() + 1000),
            "SHIM_CHOWN_LOG": str(chown_log),
        }
        return pod_copy, artifacts, chown_log, env

    def test_sigterm_stops_server_session_and_runs_finish_chown(self):
        for nnodes in (1, 2):
            with (
                self.subTest(nnodes=nnodes),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                server_pid_file = root / "server.pid"
                stub_server = root / "stub_server.py"
                stub_server.write_text(
                    "import os, pathlib, signal, sys, time\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
                    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                    "time.sleep(60)\n",
                    encoding="utf-8",
                )
                container_sh = (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    f"exec {sys.executable} -B - <<'PY'\n"
                    "import sys\n"
                    f"sys.path.insert(0, {str(RUNNER_DIR)!r})\n"
                    "import recipe_runner\n"
                    "recipe_runner.RESULTS.mkdir(parents=True, exist_ok=True)\n"
                    f"cfg = {{'argv': [{sys.executable!r}, {str(stub_server)!r}, {str(server_pid_file)!r}], 'server_env': {{}}}}\n"
                    "with recipe_runner.server(cfg, 'fast_full', {}, 60):\n"
                    "    pass\n"
                    "PY\n"
                )
                pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                    root, container_sh, nnodes=nnodes, grace_s=3
                )
                with subprocess.Popen(
                    ["bash", str(pod_copy)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        server_pid = int(
                            _wait_for_file(server_pid_file, timeout_s=10.0)
                        )
                        start = time.monotonic()
                        proc.send_signal(signal.SIGTERM)
                        out, err = proc.communicate(timeout=5)
                        elapsed = time.monotonic() - start
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=5)

                self.assertEqual(proc.returncode, 143, out + err)
                self.assertLess(elapsed, 5.0)
                _wait_pid_dead(server_pid, timeout_s=3.0)
                chown_calls = chown_log.read_text(encoding="utf-8")
                self.assertIn(f"-Rh --reference={artifacts}", chown_calls)
                if nnodes == 2:
                    done = json.loads(
                        (artifacts / "ranks/barrier/rank0.done").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(done["status"], "error")
                    self.assertEqual(done["exit_code"], 143)
                    self.assertEqual(
                        (artifacts / "ranks/rank-0.status")
                        .read_text(encoding="utf-8")
                        .strip(),
                        "143",
                    )

    def test_sigterm_force_kills_sigign_grandchild_session_before_kubelet_sigkill(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            pids_file = root / "pids.json"
            container_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"exec {sys.executable} -B - <<'PY'\n"
                "import json, os, pathlib, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "grand = subprocess.Popen(\n"
                "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
                "    start_new_session=True,\n"
                ")\n"
                f"pathlib.Path({str(pids_file)!r}).write_text(json.dumps({{'child': os.getpid(), 'grand': grand.pid}}), encoding='utf-8')\n"
                "time.sleep(60)\n"
                "PY\n"
            )
            pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                root, container_sh, nnodes=1, grace_s=1
            )
            pids = {}
            with subprocess.Popen(
                ["bash", str(pod_copy)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    pids = json.loads(_wait_for_file(pids_file, timeout_s=10.0))
                    start = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    out, err = proc.communicate(timeout=5)
                    elapsed = time.monotonic() - start
                finally:
                    for p in pids.values():
                        try:
                            os.kill(p, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)

            self.assertEqual(proc.returncode, 143, out + err)
            self.assertLess(elapsed, 4.0)
            _wait_pid_dead(pids["child"], timeout_s=2.0)
            _wait_pid_dead(pids["grand"], timeout_s=2.0)
            self.assertIn(
                f"-Rh --reference={artifacts}",
                chown_log.read_text(encoding="utf-8"),
            )

    def test_workload_exit_codes_propagate_and_run_finish_chown(self):
        for expected_code in (0, 7):
            with (
                self.subTest(expected_code=expected_code),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                container_sh = f"#!/usr/bin/env bash\nexit {expected_code}\n"
                pod_copy, artifacts, chown_log, env = self._prepare_pod_sandbox(
                    root, container_sh, nnodes=1, grace_s=1
                )
                proc = subprocess.run(
                    ["bash", str(pod_copy)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(
                    proc.returncode, expected_code, proc.stdout + proc.stderr
                )
                self.assertIn(
                    f"-Rh --reference={artifacts}",
                    chown_log.read_text(encoding="utf-8"),
                )

    @unittest.skipIf(os.geteuid() == 0, "chmod 0000 is bypassed by root")
    def test_partial_retention_preserves_cpu_evidence_when_pod_files_unreadable(self):
        sha = "a" * 40
        for results_mode, sub_mode in ((0o000, 0o600), (0o700, 0o000)):
            with (
                self.subTest(results_mode=oct(results_mode), sub_mode=oct(sub_mode)),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                source = root / "scratch"
                (source / "results/evalscope/reviews").mkdir(parents=True)
                (source / "ranks/rank-1").mkdir(parents=True)
                (source / "launcher.log").write_text("timeout\n", encoding="utf-8")
                (source / "scheduler-output").write_text(
                    "job_status=timeout\n", encoding="utf-8"
                )
                (source / "recipe-phase.txt").write_text(
                    "cluster_worker\n", encoding="utf-8"
                )
                (source / "pod-status.json").write_text("{}\n", encoding="utf-8")
                (source / "provenance.json").write_text(
                    json.dumps(
                        {
                            "runtime_image": "@sha256:" + "d" * 64,
                            "recipe_tree_sha256": "c" * 64,
                        }
                    ),
                    encoding="utf-8",
                )

                # Simulate root-owned umask-077 Pod files left un-chowned after SIGKILL.
                (source / "runtime.log").write_text("pod runtime\n", encoding="utf-8")
                (source / "worker-phase.txt").write_text(
                    "server_startup\n", encoding="utf-8"
                )
                (source / "runtime-versions.json").write_text(
                    '{"sglang":"0.5.23"}\n', encoding="utf-8"
                )
                (source / "results/summary.json").write_text(
                    '{"outcome":"pass"}\n', encoding="utf-8"
                )
                (source / "results/sglang_serve_fast_full.log").write_text(
                    "serve\n", encoding="utf-8"
                )
                (source / "results/evalscope/reviews/out.json").write_text(
                    "{}\n", encoding="utf-8"
                )
                (source / "ranks/rank-1/runtime.log").write_text(
                    "rank1\n", encoding="utf-8"
                )

                try:
                    for p in (
                        source / "runtime.log",
                        source / "worker-phase.txt",
                        source / "runtime-versions.json",
                        source / "results/summary.json",
                        source / "results/sglang_serve_fast_full.log",
                    ):
                        p.chmod(sub_mode if p.parent.name == "results" else 0o000)
                    (source / "results/evalscope").chmod(sub_mode)
                    (source / "results").chmod(results_mode)
                    (source / "ranks").chmod(0o000)

                    report_path = root / "public.json"
                    env = {
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "PPU_CI_SOURCE_SHA": sha,
                        "GITHUB_RUN_ID": "999",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "RECIPE_OUTCOME": "failure",
                    }
                    with (
                        patch.dict(os.environ, env),
                        patch.object(sys, "argv", ["recipe_report", str(report_path)]),
                    ):
                        rc = report_recipe()
                    self.assertEqual(rc, 1)
                    result = json.loads(report_path.read_text(encoding="utf-8"))
                    validate(result)
                    self.assertEqual(result["outcome"], "fail")
                    self.assertIs(result["private_retention"], True)
                    self.assertEqual(result["failure_phase"], "cluster_worker")
                    self.assertEqual(result["runtime_image"], "@sha256:" + "d" * 64)
                    self.assertEqual(result["recipe_tree_sha256"], "c" * 64)

                    dest = (
                        archive
                        / "sglang/logs/sglang-for-sail/999-1"
                        / sha[:12]
                        / "fast_sanity/glm-5.3"
                    )
                    self.assertTrue((dest / "index.json").is_file())
                    index = json.loads(
                        (dest / "index.json").read_text(encoding="utf-8")
                    )
                    for kept in (
                        "launcher.log",
                        "scheduler-output",
                        "recipe-phase.txt",
                        "pod-status.json",
                        "provenance.json",
                    ):
                        self.assertIn(kept, index["files"])
                        self.assertTrue((dest / kept).is_file())
                    self.assertNotIn("runtime.log", index["files"])
                    self.assertNotIn("summary.json", index["files"])
                finally:
                    _restore_tree_perms(source)

    @unittest.skipIf(os.geteuid() == 0, "chmod 0000 is bypassed by root")
    def test_retention_remains_fail_closed_for_success_required_files_and_symlinks(
        self,
    ):
        sha = "a" * 40
        # 1) success outcome with unreadable optional or required file must fail closed
        for bad_rel in ("runtime.log", "results/summary.json"):
            with (
                self.subTest(case="success_unreadable", bad_rel=bad_rel),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                source = root / "scratch"
                (source / "results").mkdir(parents=True)
                (source / "launcher.log").write_text("ok\n", encoding="utf-8")
                (source / "provenance.json").write_text(
                    json.dumps(
                        {
                            "runtime_image": "@sha256:" + "d" * 64,
                            "recipe_tree_sha256": "c" * 64,
                        }
                    ),
                    encoding="utf-8",
                )
                (source / "runtime.log").write_text("rt\n", encoding="utf-8")
                (source / "results/summary.json").write_text(
                    '{"outcome":"pass"}\n', encoding="utf-8"
                )
                try:
                    (source / bad_rel).chmod(0o000)
                    env = {
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "PPU_CI_SOURCE_SHA": sha,
                        "GITHUB_RUN_ID": "1001",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "RECIPE_OUTCOME": "success",
                    }
                    with self.assertRaises(PermissionError):
                        retain(env)
                    report_path = root / "public.json"
                    with (
                        patch.dict(os.environ, env),
                        patch.object(sys, "argv", ["recipe_report", str(report_path)]),
                    ):
                        self.assertEqual(report_recipe(), 1)
                    result = json.loads(report_path.read_text(encoding="utf-8"))
                    validate(result)
                    self.assertEqual(result["outcome"], "fail")
                    self.assertIs(result["private_retention"], False)
                    self.assertEqual(result["failure_phase"], "private_retention")
                finally:
                    _restore_tree_perms(source)

        # 2) partial failure with unreadable required launcher.log must fail closed
        with (
            self.subTest(case="partial_unreadable_launcher"),
            tempfile.TemporaryDirectory() as raw_root,
        ):
            root = Path(raw_root).resolve()
            archive = root / "archive"
            archive.mkdir(mode=0o700)
            source = root / "scratch"
            source.mkdir(parents=True)
            (source / "launcher.log").write_text("x\n", encoding="utf-8")
            try:
                (source / "launcher.log").chmod(0o000)
                env = {
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "glm-5.3",
                    "PPU_CI_SOURCE_SHA": sha,
                    "GITHUB_RUN_ID": "1002",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "PPU_CI_ARTIFACT_DIR": str(source),
                    "RECIPE_OUTCOME": "failure",
                }
                with self.assertRaises(PermissionError):
                    retain(env)
            finally:
                _restore_tree_perms(source)

        # 3) partial failure with symlinked file or results dir must still raise ValueError
        for kind in ("file_symlink", "dir_symlink"):
            with (
                self.subTest(case=kind),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root).resolve()
                archive = root / "archive"
                archive.mkdir(mode=0o700)
                outside = root / "outside"
                outside.mkdir()
                (outside / "secret.txt").write_text("SECRET\n", encoding="utf-8")
                (outside / "summary.json").write_text(
                    '{"outcome":"pass"}\n', encoding="utf-8"
                )
                source = root / "scratch"
                source.mkdir(parents=True)
                (source / "launcher.log").write_text("ok\n", encoding="utf-8")
                if kind == "file_symlink":
                    (source / "results").mkdir()
                    (source / "runtime.log").symlink_to(outside / "secret.txt")
                else:
                    (source / "results").symlink_to(outside)
                env = {
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "glm-5.3",
                    "PPU_CI_SOURCE_SHA": sha,
                    "GITHUB_RUN_ID": "1003",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "PPU_CI_ARTIFACT_DIR": str(source),
                    "RECIPE_OUTCOME": "failure",
                }
                with self.assertRaises(ValueError):
                    retain(env)
                dest = (
                    archive
                    / "sglang/logs/sglang-for-sail/1003-1"
                    / sha[:12]
                    / "fast_sanity/glm-5.3"
                )
                self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()

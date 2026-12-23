# SPDX-License-Identifier: Apache-2.0
"""One-off two-sided access check with an isolated random marker."""

import errno
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
STATE = BASE / ".dg-probe.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def inspect_tree(root):
    result = {}
    for label, path in (
        ("volume", root.parents[1]),
        ("parent", root.parent),
        ("root", root),
    ):
        try:
            mode = path.lstat().st_mode
            result[label] = "dir" if stat.S_ISDIR(mode) else "other"
            if result[label] == "dir":
                result[label + "_write"] = os.access(path, os.W_OK)
        except OSError as exc:
            result[label] = errno.errorcode.get(exc.errno, "error")
    if result["root"] == "dir" and root.resolve() == root:
        result["read_search"] = os.access(root, os.R_OK | os.X_OK)
        result["mount_ro"] = bool(os.statvfs(root).f_flag & os.ST_RDONLY)
        try:
            with os.scandir(root) as scan:
                next(scan, None)
            result["list"] = True
        except OSError:
            result["list"] = False
    return result


def probe_dir(state):
    return Path(state["root"]) / (".dg-permission-" + state["id"])


def cpu(state):
    root = Path(state["root"])
    result = inspect_tree(root)
    work = probe_dir(state)
    if "list" not in result:
        return result
    try:
        work.mkdir(mode=0o755)
        state["created"] = True
        STATE.write_text(json.dumps(state))
        (work / "pending").write_text(state["id"])
        (work / "pending").replace(work / "marker")
        result["write_read"] = (work / "marker").read_text() == state["id"]
        os.link(work / "marker", work / "alias")
        result["link"] = (work / "alias").samefile(work / "marker")
        (work / "temp").symlink_to("marker")
        (work / "temp").replace(work / "current")
        result["switch"] = (work / "current").read_text() == state["id"]
    except OSError as exc:
        result["cpu_error"] = errno.errorcode.get(exc.errno, "error")
    return result


def prepare():
    import recipe_cluster_config as config
    import recipe_image

    root = Path(os.environ["PPU_CI_DEEPGEMM_SNAPSHOT_ROOT"])
    if (
        not root.is_absolute()
        or root.parts[-2:] != ("operator_cache", "deepgemm")
        or ".." in root.parts
    ):
        raise ValueError("invalid target")
    state = dict(root=str(root), id=secrets.token_hex(16), created=False)
    STATE.write_text(json.dumps(state))
    state["cpu"] = cpu(state)
    STATE.write_text(json.dumps(state))
    print("CPU_RESULTS", json.dumps(state["cpu"], sort_keys=True), flush=True)
    infra = BASE / ".ppu-infra"
    if (
        subprocess.check_output(
            ["git", "-C", str(infra), "rev-parse", "HEAD"], text=True
        ).strip()
        != config.BACKEND_SHA
    ):
        raise ValueError("infra mismatch")
    settings = config.load_settings(
        config.staging_root(infra) / config.CONFIG_NAME,
        os.environ["PPU_CI_K8S_CONFIG_SHA256"],
    )
    env = {**os.environ, **settings}
    resolved = recipe_image.resolve_target(env)
    if not resolved.get("expected_digest"):
        raise ValueError("require pinned image")
    jit = env["PPU_CI_JIT_ROOT"]
    if not jit.startswith("/") or any(x in jit for x in ":,\r\n"):
        raise ValueError("bad JIT mount")
    logs = tempfile.mkdtemp(prefix="dg-access-")
    (Path(os.environ["RUNNER_TEMP"]) / "dg-log-dir").write_text(logs)
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        for key, value in (
            ("image", resolved["pull_ref"]),
            ("host_volumes", jit + ":/recipe-jit"),
            ("log_dir", logs),
        ):
            print("::add-mask::" + value, flush=True)
            print(key + "=" + value, file=stream)
    print("Resolved pinned runtime and private logs.")


def attempt(path, flags):
    try:
        handle = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        return errno.errorcode.get(exc.errno, "error")
    os.close(handle)
    if flags & os.O_CREAT:
        path.unlink()
    return "WRITABLE"


def worker(state):
    root = Path(state["root"])
    result = inspect_tree(root)
    marker = probe_dir(state) / "marker"
    if "list" in result:
        try:
            result["marker_read"] = marker.read_text() == state["id"]
        except OSError as exc:
            result["marker_read"] = errno.errorcode.get(exc.errno, "error")
        if result["marker_read"] is True:
            result["marker_write"] = attempt(marker, os.O_WRONLY | os.O_APPEND)
        result["create"] = attempt(
            root / (".dg-write-" + state["id"]), os.O_WRONLY | os.O_CREAT | os.O_EXCL
        )
    print("DG_ACCESS_RESULT " + json.dumps(result, sort_keys=True), flush=True)
    time.sleep(8)


def finish(state):
    clean = True
    if state["created"]:
        d = probe_dir(state)
        if not stat.S_ISDIR(d.lstat().st_mode):
            raise ValueError("unexpected fixture")
        for name in ("current", "temp", "alias", "pending", "marker"):
            (d / name).unlink(missing_ok=True)
        d.rmdir()
    if (Path(state["root"]) / (".dg-write-" + state["id"])).exists():
        clean = False
    print("CPU_CLEANUP", clean)
    STATE.unlink()
    cpu_data = state["cpu"]
    info = Path(os.environ["RUNNER_TEMP"]) / "dg-log-dir"
    reports = []
    if info.is_file():
        for log in Path(info.read_text()).glob("*/monitor.log"):
            for line in log.read_text(errors="replace").splitlines():
                if match := re.search(
                    r"DG_ACCESS_RESULT (\{[a-zA-Z0-9_, :\"{}]+\})", line
                ):
                    reports.append(json.loads(match[1]))
    if not reports:
        raise SystemExit("Worker result unavailable")
    data = reports[-1]
    print("POD_RESULTS", json.dumps(data, sort_keys=True))
    print("CPU_RESULTS", json.dumps(cpu_data, sort_keys=True))
    denied = ("EACCES", "EPERM", "EROFS")
    good_cpu = all(
        cpu_data.get(k) is True
        for k in ("list", "read_search", "write_read", "link", "switch")
    )
    good_pod = (
        all(data.get(k) is True for k in ("list", "read_search", "marker_read"))
        and data.get("root_write") is False
        and data.get("create") in denied
        and data.get("marker_write") in denied
    )
    print(
        "ACCESS_CHECK", "runner_rw", good_cpu, "worker_ro", good_pod, "cleanup", clean
    )
    if not good_cpu or not good_pod or not clean:
        raise SystemExit("Required shared-store permissions not verified")


if __name__ == "__main__":
    os.umask(0o022)
    try:
        if sys.argv[1] == "prepare":
            prepare()
        elif sys.argv[1] == "worker":
            worker(json.loads(STATE.read_text()))
        elif sys.argv[1] == "finish" and STATE.exists():
            finish(json.loads(STATE.read_text()))
    except Exception as error:
        raise SystemExit("Probe unavailable: " + type(error).__name__) from None

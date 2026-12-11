# SPDX-License-Identifier: Apache-2.0
"""Remove a deleted branch's DeepGEMM dispatch cache from shared storage."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

# Keep the staging configuration, dispatch path and lock compatible with
# the Fast Sanity cache publishers on the release branches.
BACKEND_SHA = "b8bccd58db59ba91b42fef8dd89749585afae94d"
CONFIG_NAME = ".sglang-recipe-ci-v0523"
SETTINGS = {
    "PPU_CI_K8S_STAGE_ROOT",
    "PPU_CI_K8S_PRIVATE_WORKER_ROOT",
    "PPU_CI_PRIVATE_RESULTS_ROOT",
    "PPU_CI_K8S_RUNTIME_DIGEST",
    "PPU_CI_RUNTIME_IMAGE",
    "PPU_CI_RECIPE_IMAGE_REPO",
    "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
    "PPU_CI_JIT_ROOT",
    "PPU_CI_HF_CACHE_ROOT",
    "PPU_CI_GLM53_MODEL_REVISION",
    "PPU_CI_DSV4_FLASH_MODEL_REVISION",
    "PPU_CI_GLM53_MODEL_PATH",
    "PPU_CI_DSV4_FLASH_MODEL_PATH",
    "PPU_CI_GSM8K_PATH",
    "PPU_CI_TARGET_MODEL_PATH",
    "PPU_CI_EAGLE3_MODEL_PATH",
    "PPU_CI_DFLASH_MODEL_PATH",
    "PPU_CI_MLA_MODEL_PATH",
    "PPU_CI_EVAL_CACHE",
}


def staging_root(backend):
    # The pinned Action defines the shared staging mount. Read its contract
    # locally so the mount path never needs to appear in this repository.
    stage_script = backend / "cluster-run/scripts/stage-source.sh"
    manifest_path = (
        stage_script
        if stage_script.is_file() and not stage_script.is_symlink()
        else backend / "cluster-run/action.yml"
    )
    manifest = manifest_path.read_text(encoding="utf-8")
    (root,) = re.findall(
        r'^\s*STAGE_TARBALL="(/[A-Za-z0-9_./-]+)/\$\{GITHUB_RUN_ID\}-',
        manifest,
        re.MULTILINE,
    )
    return Path(root)


def load_settings(directory, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("invalid configuration digest")
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.fstat(fd).st_mode & 0o007:
            raise ValueError("configuration directory is accessible to others")
        # Keep existing workflow runs pinned to their original configuration.
        try:
            handle = os.open(
                f"config.{expected}.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd
            )
        except FileNotFoundError:
            handle = os.open("config.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(handle, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o007:
                raise ValueError("invalid configuration permissions")
            payload = stream.read(8193)
    finally:
        os.close(fd)
    if len(payload) > 8192 or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("configuration digest mismatch")
    document = json.loads(payload)
    values = document["settings"]
    if set(values) - SETTINGS or not all(isinstance(v, str) for v in values.values()):
        raise ValueError("unknown configuration key")
    return values


@contextmanager
def lock(path, *, exclusive):
    if path.resolve() != path:
        raise ValueError("noncanonical cache lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def branch_dir(dispatch, ref):
    if not ref.startswith("refs/heads/") or not ref.removeprefix("refs/heads/"):
        raise ValueError("expected full branch ref")
    return dispatch / hashlib.sha256(ref.encode()).hexdigest()


def branch_head(ref):
    # matching-refs returns a list even for an absent branch. Never interpret
    # a permission, network or API error as proof of deletion.
    url = "https://api.github.com/repos/t-head/sglang-for-sail/git/matching-refs/"
    request = Request(
        url + quote(ref.removeprefix("refs/")),
        headers={"Authorization": "Bearer " + os.environ["PPU_CI_REF_TOKEN"]},
    )
    with urlopen(request, timeout=15) as response:
        matches = json.load(response)
        if not isinstance(matches, list) or 'rel="next"' in response.headers.get(
            "Link", ""
        ):
            raise ValueError("incomplete branch lookup")
    return next((item["object"]["sha"] for item in matches if item["ref"] == ref), None)


def delete_branch(root, event):
    if event["ref_type"] != "branch":
        return
    ref = "refs/heads/" + event["ref"]
    dispatch = root / ".deepgemm-seeds-v2" / "dispatch"
    target = branch_dir(dispatch, ref)
    if dispatch.resolve() != dispatch:
        raise ValueError("noncanonical dispatch root")
    if not dispatch.exists():
        return
    with lock(dispatch / ".branches.lock", exclusive=True):
        if target.is_symlink():
            raise ValueError("invalid branch cache")
        if not target.exists():
            return
        if branch_head(ref) is not None:
            print("Branch exists again. Keeping its cache.")
            return
        # Keep the exact path retryable if removal is interrupted.
        shutil.rmtree(target)
    print("Removed deleted branch's DeepGEMM cache.")


def main():
    if os.environ["GITHUB_EVENT_NAME"] != "delete":
        raise ValueError("expected a deletion event")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if event["ref_type"] != "branch":
        return
    backend = Path(os.environ["GITHUB_WORKSPACE"]) / ".ppu-infra"
    head = subprocess.check_output(
        ["git", "-C", str(backend), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
    )
    if head.decode().strip() != BACKEND_SHA:
        raise ValueError("Cluster Run revision mismatch")
    directory = staging_root(backend) / CONFIG_NAME
    expected = os.environ["PPU_CI_K8S_CONFIG_SHA256"]
    load_settings(directory, expected)
    retained = directory / "output/retained"
    retained.mkdir(mode=0o700, exist_ok=True)
    info = retained.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("invalid private results directory")
    if info.st_uid != os.geteuid():
        raise ValueError("the runner does not own the private results directory")
    delete_branch(retained, event)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        print("::error::DeepGEMM branch cache cleanup failed", file=sys.stderr)
        raise SystemExit(2) from None

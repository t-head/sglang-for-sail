# SPDX-License-Identifier: Apache-2.0
"""Coordinate access to branch-scoped caches with GitHub branch deletion."""

import fcntl
import hashlib
import json
import os
import shutil
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

DEEPGEMM_CACHE_ROOT = Path("/nas_aisw/sglang_ci")
SEED_DIRECTORY = ".deepgemm-seeds-v2"


def cache_directory():
    """Resolve the same private NAS directory for the runner and branch cleanup."""
    if DEEPGEMM_CACHE_ROOT.resolve() != DEEPGEMM_CACHE_ROOT:
        raise ValueError("noncanonical DeepGEMM cache root")
    # Only create the project directory on an existing NAS mount.
    DEEPGEMM_CACHE_ROOT.mkdir(mode=0o700, exist_ok=True)
    directory = DEEPGEMM_CACHE_ROOT / SEED_DIRECTORY
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("invalid private DeepGEMM cache directory")
    if info.st_uid != os.geteuid():
        raise ValueError("the runner does not own the DeepGEMM cache directory")
    return directory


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


def tested_branch():
    """Return the same-repository branch whose exact commit the worker tests."""
    event = os.environ.get("GITHUB_EVENT_NAME")
    tested_sha = os.environ["PPU_CI_SOURCE_SHA"]
    if event == "workflow_dispatch":
        ref = os.environ.get("GITHUB_REF", "")
        if ref.startswith("refs/heads/") and os.environ.get("GITHUB_SHA") == tested_sha:
            return ref
    elif event == "pull_request_target":
        # GITHUB_REF and GITHUB_SHA identify the base for this event.
        with open(os.environ["GITHUB_EVENT_PATH"]) as stream:
            head = json.load(stream)["pull_request"]["head"]
        repo_id = (head.get("repo") or {}).get("id")
        if (
            repo_id
            and str(repo_id) == os.environ.get("GITHUB_REPOSITORY_ID")
            and head["sha"] == tested_sha
            and head["ref"]
        ):
            return "refs/heads/" + head["ref"]
    return None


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


@contextmanager
def branch_guard(target, *, publishing):
    # The shared lock lives outside all branch directories. Deletion waits for
    # copies and commits, while unrelated branches can publish concurrently.
    for directory in target.parents:
        dispatch = directory.parent
        if dispatch.name != "dispatch" or dispatch.parent.name != SEED_DIRECTORY:
            continue
        ref = tested_branch()
        if (
            not ref
            or directory != branch_dir(dispatch, ref)
            or dispatch.resolve() != dispatch
        ):
            raise ValueError("invalid branch cache destination")
        dispatch.mkdir(mode=0o700, parents=True, exist_ok=True)
        with lock(dispatch / ".branches.lock", exclusive=False):
            # A job already running when its branch was deleted must not
            # recreate the directory after cleanup.
            if publishing and branch_head(ref) != os.environ["PPU_CI_SOURCE_SHA"]:
                raise ValueError("source branch no longer points at this revision")
            yield
        return
    yield


def delete_branch(event):
    if event["ref_type"] != "branch":
        return
    ref = "refs/heads/" + event["ref"]
    dispatch = cache_directory() / "dispatch"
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


def protected_scope():
    event = os.environ.get("GITHUB_EVENT_NAME")
    if event == "pull_request_target":
        # Older callers only provide the event base. An explicitly empty gate
        # output means the protected snapshot could not be identified.
        base = os.environ.get(
            "PPU_CI_PR_TARGET_BRANCH", os.environ.get("GITHUB_BASE_REF")
        )
        ref = f"refs/heads/{base}" if base else ""
    elif event == "push" or (
        event == "workflow_dispatch"
        and os.environ.get("GITHUB_REF_PROTECTED") == "true"
    ):
        ref = os.environ.get("GITHUB_REF", "")
    else:
        return None
    if ref.startswith("refs/heads/") and ref != "refs/heads/":
        return branch_dir(Path("protected/branches"), ref)
    return None


if __name__ == "__main__":
    scope = None
    if sys.argv[1:] == ["--cache-directory"]:
        print(cache_directory())
    elif sys.argv[1:] == ["--protected-scope"]:
        scope = protected_scope()
    elif ref := tested_branch():
        scope = branch_dir(Path("dispatch"), ref)
    elif os.environ.get("GITHUB_EVENT_NAME") in ("push", "pull_request_target"):
        scope = protected_scope()
    if scope is not None:
        print(scope)

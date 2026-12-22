# SPDX-License-Identifier: Apache-2.0
"""Offline writer for trusted DeepGEMM warmups. Never run this in a PR worker."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepgemm_snapshot as dg


@contextmanager
def writer(store: Path, timeout: float = 60):
    store.mkdir(mode=0o755, parents=True, exist_ok=True)
    guard = store / ".publishing"
    end = time.monotonic() + timeout
    while True:
        try:
            guard.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= end:
                # No automatic lock stealing on slow or disconnected nodes.
                raise TimeoutError("DeepGEMM publisher busy") from None
            time.sleep(0.1)
    try:
        versions = store / "snapshots"
        versions.mkdir(exist_ok=True)
        yield dg.directory(versions)
    finally:
        guard.rmdir()


def revisions(versions: Path) -> list[str]:
    return sorted(p.name for p in versions.iterdir() if dg.REVISION.fullmatch(p.name))


def select(store: Path, revision: str) -> None:
    link = store / (".current-" + uuid.uuid4().hex)
    link.symlink_to("snapshots/" + revision)
    try:
        os.replace(link, store / "current")
    finally:
        link.unlink(missing_ok=True)


def prune(versions: Path, active: str) -> None:
    # Keep a rolled-back head even when an operator selects an older revision.
    for name in revisions(versions)[:-3]:
        if name != active:
            shutil.rmtree(dg.directory(versions / name))


def inspect_input(source: Path) -> dict:
    if source.resolve() != source:
        raise ValueError("expected a canonical trusted warmup directory")
    entries = {}
    for kernel in dg.directory(source / "cache").glob("kernel.*"):
        if not dg.KEY.fullmatch(kernel.name):
            raise ValueError("invalid kernel name")
        files = {f.name for f in dg.directory(kernel).iterdir()}
        if len(files) != 2 or "kernel.cu" not in files or not files & dg.BINARIES:
            raise ValueError("expected source and one compiled kernel")
        entries[kernel.name] = {name: dg.digest(kernel / name) for name in files}
    if not entries:
        raise ValueError("no kernels to publish")
    return entries


def verify(path: Path, entries: dict) -> None:
    for key, files in entries.items():
        for name, expected in files.items():
            if dg.digest(dg.directory(path / key) / name) != expected:
                raise ValueError("snapshot verification failed")


def publish(store: Path, source: Path) -> str:
    incoming = inspect_input(source)
    with writer(store) as versions:
        # Another machine may have published while the current job compiled.
        previous = {}
        names = revisions(versions)
        if os.path.lexists(store / "current"):
            head = dg.current(store)
            old, previous = dg.manifest(store, head)
            for key in previous.keys() & incoming.keys():
                if previous[key] != incoming[key]:
                    raise ValueError("conflicting kernel under the same native key")
            if incoming.keys() <= previous.keys():
                verify(old, previous)
                prune(versions, head)
                return head
        elif names:
            raise ValueError("missing current pointer; select a verified revision")
        revision = f"v{1 + (int(names[-1][1:]) if names else 0):012d}"
        if not dg.REVISION.fullmatch(revision):
            raise OverflowError("snapshot sequence exhausted")
        entries = previous | incoming
        with tempfile.TemporaryDirectory(dir=versions) as tmp:
            candidate = Path(tmp) / "ready"
            cache = candidate / "cache"
            for key, files in entries.items():
                dest = cache / key
                dest.mkdir(parents=True)
                for name in files:
                    if key in previous:
                        os.link(dg.regular(dg.directory(old / key) / name), dest / name)
                    else:
                        shutil.copyfile(
                            dg.regular(source / "cache" / key / name), dest / name
                        )
                        (dest / name).chmod(0o444)
            verify(cache, entries)
            (candidate / "manifest.json").write_text(
                json.dumps(entries, sort_keys=True)
            )
            candidate.rename(versions / revision)
        select(store, revision)
        prune(versions, revision)
        return revision


def rollback(store: Path, revision: str) -> str:
    with writer(store):
        verify(*dg.manifest(store, revision))
        select(store, revision)
    return revision


if __name__ == "__main__":
    cli = dg.parser()
    cli.description = __doc__
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--publish", type=Path, metavar="TRUSTED_JIT_DIR")
    action.add_argument("--rollback", metavar="REVISION")
    args = cli.parse_args()
    root = dg.namespace(args.root, args.sdk, args.version, args.board)
    if args.publish:
        print(publish(root, args.publish))
    else:
        print(rollback(root, args.rollback))

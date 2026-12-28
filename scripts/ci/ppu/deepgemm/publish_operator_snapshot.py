# SPDX-License-Identifier: Apache-2.0
"""Offline writer for trusted operator warmups. Never run this in a PR worker."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import operator_snapshot as snapshot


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
                raise TimeoutError("operator publisher busy") from None
            time.sleep(0.1)
    try:
        versions = store / "snapshots"
        versions.mkdir(exist_ok=True)
        snapshot.directory(versions)
        recover(store, versions)
        try:
            yield versions
        except BaseException:
            # A failed pointer switch must never consume a retention slot.
            recover(store, versions)
            raise
    finally:
        guard.rmdir()


def revisions(versions: Path) -> list[str]:
    return sorted(
        p.name for p in versions.iterdir() if snapshot.REVISION.fullmatch(p.name)
    )


def recover(store: Path, versions: Path) -> None:
    """Reconcile a writer interrupted on either side of the atomic switch."""
    staging = versions / ".building"
    if os.path.lexists(staging):
        shutil.rmtree(snapshot.directory(staging))
    for name in revisions(versions):
        path = snapshot.directory(versions / name)
        marker = path / ".pending"
        if not os.path.lexists(marker):
            continue
        try:
            active = snapshot.current(store)
        except FileNotFoundError:
            active = None
        if name == active:
            marker.unlink()
        else:
            path.rename(staging)
            shutil.rmtree(staging)


def select(store: Path, revision: str) -> None:
    link = store / (".current-" + uuid.uuid4().hex)
    link.symlink_to("snapshots/" + revision)
    try:
        os.replace(link, store / "current")
    finally:
        link.unlink(missing_ok=True)


def prune(versions: Path, active: str) -> None:
    # Never leave a partially deleted revision available for rollback.
    expired = versions / ".expired"
    try:
        if os.path.lexists(expired):
            shutil.rmtree(snapshot.directory(expired))
        inactive = [name for name in revisions(versions) if name != active]
        for name in inactive[:-2]:
            snapshot.directory(versions / name).rename(expired)
            shutil.rmtree(expired)
    except OSError as error:
        # The pointer is already committed. Retry cleanup on the next publish.
        print(f"operator snapshot cleanup deferred: {error}", file=sys.stderr)


def inspect_input(source: Path, op=snapshot.DeepGEMM) -> dict:
    if source.resolve() != source:
        raise ValueError("expected a canonical trusted warmup directory")
    cache = source / "cache"
    entries = {
        key: {name: snapshot.digest(cache / op.folder(key) / name) for name in files}
        for key, files in op.scan(cache, strict=True)
    }
    if not entries:
        raise ValueError("no kernels to publish")
    return entries


def verify(path: Path, entries: dict, op=snapshot.DeepGEMM) -> None:
    for key, files in entries.items():
        for name, expected in files.items():
            if (
                snapshot.digest(snapshot.directory(path / op.folder(key)) / name)
                != expected
            ):
                raise ValueError("snapshot verification failed")


def publish(store: Path, source: Path, op=snapshot.DeepGEMM) -> str:
    incoming = inspect_input(source, op)
    if op is snapshot.RTC:
        op.check_sdk(store, incoming)
    with writer(store) as versions:
        # Another machine may have published while the current job compiled.
        previous = {}
        names = revisions(versions)
        if os.path.lexists(store / "current"):
            head = snapshot.current(store)
            old, previous = snapshot.manifest(store, head, op)
            # Independent builds can embed different temporary filenames.
            # Keep both the published files and their manifest digests.
            for key in sorted(previous.keys() & incoming.keys()):
                duplicate = incoming.pop(key)
                if op.identity:
                    conflict = previous[key][op.identity] != duplicate[op.identity]
                else:
                    conflict = previous[key] != duplicate
                if conflict:
                    field = "source" if op.identity else "binary"
                    print(
                        f"WARNING: {op.label} {field} mismatch for {key}. "
                        "Skipping incoming entry and keeping the published kernel.",
                        file=sys.stderr,
                    )
            if not incoming:
                verify(old, previous, op)
                prune(versions, head)
                return head
        elif names:
            raise ValueError("missing current pointer; select a verified revision")
        revision = f"v{1 + (int(names[-1][1:]) if names else 0):012d}"
        if not snapshot.REVISION.fullmatch(revision):
            raise OverflowError("snapshot sequence exhausted")
        entries = previous | incoming
        candidate = versions / ".building"
        cache = candidate / "cache"
        for key, files in entries.items():
            dest = cache / op.folder(key)
            dest.mkdir(parents=True, exist_ok=True)
            for name in files:
                if key in previous:
                    os.link(
                        snapshot.regular(
                            snapshot.directory(old / op.folder(key)) / name
                        ),
                        dest / name,
                    )
                else:
                    shutil.copyfile(
                        snapshot.regular(source / "cache" / op.folder(key) / name),
                        dest / name,
                    )
                    (dest / name).chmod(0o444)
        verify(cache, entries, op)
        (candidate / "manifest.json").write_text(json.dumps(entries, sort_keys=True))
        # The pointer is the commit point. The marker distinguishes a complete
        # but never selected candidate from a published rollback target.
        (candidate / ".pending").touch()
        candidate.rename(versions / revision)
        select(store, revision)
        (versions / revision / ".pending").unlink()
        prune(versions, revision)
        return revision


def rollback(store: Path, revision: str, op=snapshot.DeepGEMM) -> str:
    with writer(store):
        verify(*snapshot.manifest(store, revision, op), op)
        select(store, revision)
    return revision


if __name__ == "__main__":
    cli = snapshot.parser()
    cli.description = __doc__
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--publish", type=Path, metavar="TRUSTED_JIT_DIR")
    action.add_argument("--rollback", metavar="REVISION")
    args = cli.parse_args()
    op = snapshot.OPERATORS[args.operator]
    root = snapshot.namespace(args.root, args.sdk, args.version, args.board, op)
    if args.publish:
        print(publish(root, args.publish, op))
    else:
        print(rollback(root, args.rollback, op))

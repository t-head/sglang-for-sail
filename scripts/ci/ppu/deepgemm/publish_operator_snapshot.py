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
        key: {
            name: snapshot.artifact_digest(cache / op.folder(key) / name, files, op)
            for name in files
        }
        for key, files in op.scan(cache, strict=True)
    }
    if not entries:
        raise ValueError("no kernels to publish")
    if op is snapshot.Triton:
        for key, files in entries.items():
            # Validate all child references without rewriting trusted input.
            op.relocate(cache / key, None, files)
    return entries


def verify(path: Path, entries: dict, op=snapshot.DeepGEMM) -> None:
    for key, files in entries.items():
        folder = snapshot.entry_dir(path, op, key)
        for name, expected in files.items():
            if snapshot.artifact_digest(folder / name, files, op) != expected:
                raise ValueError("snapshot verification failed")


def warn_conflict(op, key, kept, duplicate):
    if op.identity:
        conflict = kept[op.identity] != duplicate[op.identity]
    else:
        conflict = kept != duplicate
    if conflict:
        field = "source" if op.identity else "binary"
        print(
            f"WARNING: {op.label} {field} mismatch for {key}. "
            "Skipping incoming entry and keeping the published kernel.",
            file=sys.stderr,
        )


class Batch:
    """Collect validated, read-only worker deltas before acquiring the store lock."""

    def __init__(self, store, op):
        self.store = store
        self.op = op
        self.entries = {}
        self.origins = {}

    def add(self, source):
        entries = inspect_input(source, self.op)
        if self.op is snapshot.RTC:
            self.op.check_sdk(self.store, entries)
        for key, files in entries.items():
            if key in self.entries:
                warn_conflict(self.op, key, self.entries[key], files)
            else:
                self.entries[key] = files
                self.origins[key] = source / "cache"


def publish(store: Path, source: Path, op=snapshot.DeepGEMM) -> str:
    batch = Batch(store, op)
    batch.add(source)
    return commit(batch)


def commit(batch: Batch, *, skip_unchanged: bool = False) -> str | None:
    """Return the verified revision, or None for a redundant CI delta."""
    store, op = batch.store, batch.op
    incoming = batch.entries.copy()
    if not incoming:
        raise ValueError("no kernels to publish")
    with writer(store) as versions:
        # Another machine may have published while the current job compiled.
        previous = {}
        names = revisions(versions)
        head = None
        if os.path.lexists(store / "current"):
            head = snapshot.current(store)
            old, previous = snapshot.manifest_index(store, head, op)
        elif names:
            raise ValueError("missing current pointer; select a verified revision")
        elif op is snapshot.FlashInfer:
            # First publication into an image-specific store must preserve
            # compatible offline modules omitted from the worker's delta.
            seed = snapshot.flashinfer_seed(store)
            if seed is not None:
                old, previous = seed
        if previous:
            # Independent builds can embed different temporary filenames.
            # Keep both the published files and their manifest digests.
            for key in sorted(previous.keys() & incoming.keys()):
                if op is snapshot.FlashInfer and op.incomplete_module(
                    key, previous[key]
                ):
                    # Only a legacy, unlinked module may be superseded. Validate
                    # the old inputs and leave its rollback revision untouched.
                    verify(old, {key: previous[key]}, op)
                    del previous[key]
                    continue
                warn_conflict(op, key, previous[key], incoming.pop(key))
            # Another publisher may have committed the entire worker delta.
            # Only a no-op may skip walking old aliases and hashing payloads.
            if head is not None and not incoming and skip_unchanged:
                prune(versions, head)
                return None
            snapshot.verify_links(old, previous, op)
            if head is not None and not incoming:
                verify(old, previous, op)
                prune(versions, head)
                return head
        revision = f"v{1 + (int(names[-1][1:]) if names else 0):012d}"
        if not snapshot.REVISION.fullmatch(revision):
            raise OverflowError("snapshot sequence exhausted")
        entries = previous | incoming
        candidate = versions / ".building"
        cache = candidate / "cache"
        for key, files in entries.items():
            dest = cache / op.folder(key)
            dest.mkdir(parents=True, exist_ok=True)
            origin = snapshot.entry_dir(
                old if key in previous else batch.origins[key], op, key
            )
            for name in files:
                linked = head is not None and key in previous
                snapshot.copy_artifact(
                    origin / name, dest / name, files, op, hardlink=linked
                )
                if not linked and not (dest / name).is_symlink():
                    (dest / name).chmod(0o444)
        if op is snapshot.Triton:
            links = snapshot.triton_links(cache, entries)
            (candidate / "links.json").write_text(json.dumps(links, sort_keys=True))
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
    root = snapshot.namespace(
        args.root, args.sdk, args.version, args.board, op, image=args.image
    )
    if args.publish:
        print(publish(root, args.publish, op))
    else:
        print(rollback(root, args.rollback, op))

# SPDX-License-Identifier: Apache-2.0
"""Read the portable v1 operator snapshot format into a fresh private cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_cache import DirectoryCache, FlashInfer, TileLang, Triton

REVISION = re.compile(r"v[0-9]{12}")
IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
KEY = re.compile(r"kernel\.[a-zA-Z0-9_.-]+\.[0-9a-f]{32}")
BINARIES = {"kernel.cubin", "kernel.hgbin"}


class DeepGEMM:
    name = "deepgemm"
    label = "DeepGEMM"
    package = "deep-gemm"
    identity = "kernel.cu"

    @staticmethod
    def versions(sdk, library):
        return sdk, library

    @staticmethod
    def folder(key):
        return key

    @staticmethod
    def validate(key, files):
        if (
            not KEY.fullmatch(key)
            or len(files) != 2
            or "kernel.cu" not in files
            or not BINARIES.intersection(files)
        ):
            raise ValueError("invalid DeepGEMM entry")

    @staticmethod
    def scan(cache, *, strict):
        for item in directory(cache).glob("kernel.*"):
            try:
                files = {f.name for f in directory(item).iterdir()}
                if not strict:
                    # A private JIT cache can contain locks and partial builds.
                    files &= BINARIES | {"kernel.cu"}
                    for name in files:
                        regular(item / name)
                DeepGEMM.validate(item.name, files)
            except (ValueError, FileNotFoundError, NotADirectoryError):
                if strict:
                    raise
                continue
            yield item.name, files


class RTC:
    """The SDK selects a binary by chip directory and the entire native filename."""

    name = "rtc"
    label = "RTC"
    package = None
    identity = None
    chip = re.compile(r"PPU[0-9]{4}")
    binary = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,250}\.bin")

    @staticmethod
    def versions(sdk, library):
        if library is not None:
            raise ValueError("RTC is bundled with the SDK")
        return (sdk,)

    @staticmethod
    def folder(key):
        return key.partition("/")[0]

    @staticmethod
    def validate(key, files):
        chip, _, name = key.partition("/")
        if (
            not RTC.chip.fullmatch(chip)
            or not RTC.binary.fullmatch(name)
            or set(files) != {name}
        ):
            raise ValueError("invalid RTC entry")

    @staticmethod
    def check_sdk(store, entries):
        # RTC names embed the SDK release. Refuse mislabeled binaries even
        # when a worker supplied internally consistent checksums.
        prefix = store.parent.name + "_"
        if any(not key.partition("/")[2].startswith(prefix) for key in entries):
            raise ValueError("RTC filename does not match SDK release")

    @staticmethod
    def scan(cache, *, strict):
        for chip in directory(cache).iterdir():
            if not RTC.chip.fullmatch(chip.name):
                if strict:
                    raise ValueError("invalid RTC chip directory")
                continue
            for item in directory(chip).iterdir():
                if not strict and not item.name.endswith(".bin"):
                    continue
                key = f"{chip.name}/{item.name}"
                RTC.validate(key, {item.name})
                yield key, {item.name}


OPERATORS = {op.name: op for op in (DeepGEMM, RTC, Triton, FlashInfer, TileLang)}


def namespace(
    root: Path, sdk: str, version: str | None, board: str, op=DeepGEMM, *, image=None
) -> Path:
    fields = (*op.versions(sdk, version), board)
    for part in fields:
        if not part or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", part):
            raise ValueError("invalid operator compatibility field")
    path = root.joinpath("v1", *fields)
    if op is FlashInfer:
        if not IMAGE.fullmatch(image or ""):
            raise ValueError("FlashInfer requires a pinned runtime image")
        path = path / "images" / image.removeprefix("sha256:")
    elif image is not None:
        raise ValueError("only FlashInfer uses an image namespace")
    if not root.is_absolute() or path.resolve() != path:
        raise ValueError("expected a canonical snapshot root")
    return path


def directory(path: Path) -> Path:
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("invalid snapshot directory")
    return path


def regular(path: Path, *, allow_empty=False) -> Path:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (not allow_empty and not info.st_size):
        raise ValueError("invalid snapshot file")
    return path


def digest(path: Path, *, allow_empty=False) -> str:
    result = hashlib.sha256()
    with regular(path, allow_empty=allow_empty).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def entry_dir(cache, op, key):
    # Nested native keys must not traverse a symlink at any level.
    path = cache
    for part in op.folder(key).split("/"):
        path = directory(path / part)
    return path


def allow_empty(op, name):
    return op is FlashInfer and name.endswith((".log", ".lock"))


def artifact(path, files, op):
    """Return the regular payload. Only a validated Triton alias can redirect."""
    if op is Triton and path.suffix == ".cubin" and path.is_symlink():
        return regular(path.parent / Triton.link(path, files))
    return regular(path, allow_empty=allow_empty(op, path.name))


def artifact_digest(path, files, op):
    if op is Triton and path.suffix == ".cubin" and path.is_symlink():
        path = path.parent / Triton.link(path, files)
    return digest(path, allow_empty=allow_empty(op, path.name))


def preserve_build_time(src, dst, op):
    # Ninja compares object mtimes against .ninja_deps. Preserve nanoseconds
    # on each copy, without carrying permissions or touching shared hard links.
    if op is FlashInfer:
        mtime = src.lstat().st_mtime_ns
        os.utime(dst, ns=(mtime, mtime), follow_symlinks=False)


def copy_artifact(src, dst, files, op, *, hardlink=False):
    payload = artifact(src, files, op)
    if payload != src:
        dst.symlink_to(payload.name)
    elif hardlink:
        os.link(src, dst)
    else:
        shutil.copyfile(src, dst)
        preserve_build_time(src, dst, op)


def triton_links(cache, entries):
    links = {}
    for key, files in entries.items():
        for name in files:
            if not name.endswith(".cubin"):
                continue
            path = directory(cache / key) / name
            if path.is_symlink():
                target = Triton.link(path, files)
                if files[name] != files[target]:
                    raise ValueError("Triton link digest mismatch")
                links[f"{key}/{name}"] = target
    return links


def current(store: Path) -> str:
    target = os.readlink(store / "current")
    if not target.startswith("snapshots/") or not REVISION.fullmatch(target[10:]):
        raise ValueError("invalid operator snapshot pointer")
    return target[10:]


def manifest_index(
    store: Path, revision: str, op, *, expected_digest=None
) -> tuple[Path, dict]:
    """Read validated keys and digests without walking the kernel directories."""
    if not REVISION.fullmatch(revision):
        raise ValueError("invalid operator revision")
    path = directory(directory(store / "snapshots") / revision)
    data = regular(path / "manifest.json").read_bytes()
    if (
        expected_digest is not None
        and hashlib.sha256(data).hexdigest() != expected_digest
    ):
        raise ValueError("offline seed manifest mismatch")
    entries = json.loads(data)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("empty operator snapshot")
    for key, files in entries.items():
        if not isinstance(files, dict) or not all(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
            for value in files.values()
        ):
            raise ValueError("invalid snapshot digests")
        op.validate(key, files)
    if op is RTC:
        RTC.check_sdk(store, entries)
    return directory(path / "cache"), entries


def flashinfer_seed(store: Path):
    """Bootstrap only from the exact offline revision built in this image."""
    if store.parent.name != "images" or not re.fullmatch("[0-9a-f]{64}", store.name):
        return None
    legacy = store.parent.parent
    try:
        revision = current(legacy)
        path = directory(directory(legacy / "snapshots") / revision)
        seed = json.loads(regular(path / "seed.json").read_bytes())
    except FileNotFoundError:
        return None
    # Older incremental snapshots have no verified per-image provenance.
    expected = {
        "operator": FlashInfer.name,
        "sdk": legacy.parent.parent.name,
        "version": legacy.parent.name,
        "board": legacy.name,
        "image": "sha256:" + store.name,
    }
    if not isinstance(seed, dict) or any(seed.get(k) != v for k, v in expected.items()):
        return None
    checksum = seed.get("manifest_sha256")
    if not isinstance(checksum, str) or not re.fullmatch("[a-f0-9]{64}", checksum):
        return None
    return manifest_index(legacy, revision, FlashInfer, expected_digest=checksum)


def verify_links(cache: Path, entries: dict, op) -> None:
    if op is Triton:
        links = json.loads(regular(cache.parent / "links.json").read_bytes())
        if links != triton_links(cache, entries):
            raise ValueError("Triton link manifest mismatch")


def manifest(store: Path, revision: str, op=DeepGEMM) -> tuple[Path, dict]:
    cache, entries = manifest_index(store, revision, op)
    verify_links(cache, entries, op)
    return cache, entries


def restore(store: Path, private: Path, op=DeepGEMM) -> int:
    return len(restore_entries(store, private, op))


def restore_entries(
    store: Path, private: Path, op=DeepGEMM, *, allow_missing=False
) -> dict:
    """Never write to the mount. Retry if retention overtakes a slow copy."""
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory(private)
    if os.path.lexists(private / "cache"):
        raise ValueError("private cache already exists")
    for attempt in range(2):
        try:
            try:
                revision = current(store)
            except FileNotFoundError:
                seed = flashinfer_seed(store) if op is FlashInfer else None
                if seed is None:
                    if allow_missing:
                        return {}
                    raise
                source, entries = seed
            else:
                source, entries = manifest(store, revision, op)
            with tempfile.TemporaryDirectory(dir=private) as tmp:
                staged = Path(tmp) / "cache"

                def unpack(key):
                    files = entries[key]
                    origin = entry_dir(source, op, key)
                    dest = staged / op.folder(key)
                    dest.mkdir(parents=True, exist_ok=True)
                    for name, expected in files.items():
                        src = origin / name
                        payload = artifact(src, files, op)
                        if payload != src:
                            # links.json already binds this alias to the verified
                            # sibling and the same digest. Never follow it to copy.
                            (dest / name).symlink_to(payload.name)
                            continue
                        checksum = hashlib.sha256()
                        with payload.open("rb") as inp, (dest / name).open("xb") as out:
                            for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                                checksum.update(chunk)
                                out.write(chunk)
                        if checksum.hexdigest() != expected:
                            raise ValueError("operator checksum mismatch")
                        preserve_build_time(payload, dest / name, op)
                    if issubclass(op, DirectoryCache) and op is not FlashInfer:
                        op.relocate(dest, private / "cache" / key, files)

                # Each kernel directory is independent. Bound concurrency on NAS
                # and finish every copy before exposing the staging directory.
                if len(entries) >= 128 and op is not RTC:
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        for _ in pool.map(unpack, entries):
                            pass
                else:
                    for key in entries:
                        unpack(key)
                if op is FlashInfer:
                    # Choose one workspace for the whole verified snapshot.
                    op.prepare_workspace(staged, private, entries)
                    # Reuse verified Ninja inputs, but leave an unfinished
                    # module eligible for export once its library is built.
                    entries = {
                        key: files
                        for key, files in entries.items()
                        if not op.incomplete_module(key, files)
                    }
                staged.rename(private / "cache")
            return entries
        except OSError:
            if attempt:
                raise
    raise AssertionError("unreachable")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--sdk", required=True)
    cli.add_argument("--operator", choices=OPERATORS, default="deepgemm")
    cli.add_argument("--version", help="Exact library build (omit only for RTC)")
    cli.add_argument("--board", required=True)
    cli.add_argument("--image", help="Pinned runtime sha256 digest (FlashInfer only)")
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("private", type=Path)
    args = cli.parse_args()
    op = OPERATORS[args.operator]
    try:
        count = restore(
            namespace(
                args.root, args.sdk, args.version, args.board, op, image=args.image
            ),
            args.private,
            op,
        )
    except (OSError, ValueError, RuntimeError):
        raise SystemExit(f"Shared {op.label} snapshot unavailable") from None
    print(f"{op.label} snapshot restored_keys={count}")

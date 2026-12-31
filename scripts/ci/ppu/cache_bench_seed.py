# SPDX-License-Identifier: Apache-2.0
"""Materialize the pinned five-library baseline in this attempt's scratch."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "v000000000001"
BOARD = "ZW-M890P"
# SHA-256 of the five original manifest.json files before the first CI update.
OLD_MANIFEST_SHA = {
    "deepgemm": "4ac96bd94f7771ba4fab25629e27568c60a6aeed967c66bb4d459af9b77488ec",
    "rtc": "880c465534e6b504b962294d270cdccfadbe6196d384c518eb0b8933678a56f8",
    "triton": "0b6b7f60fc33f45b4724d90d6b851d448f166beb793c40b21ebb824f787c4254",
    "flashinfer": "14834be699b9059fc08ba90017d9685b63dde36d3986648c578536a81ed33ddf",
    "tilelang": "0f0e4459ba7b95be7498bd2e4a856f64675a86ba066607de82d2b77b08e61674",
}


def lab_roots(plan, pod):
    return {op: base / "bench" for op, base in pod.scratch_paths(plan).items()}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _copy_group(snap, op, source, target, key, files):
    origin = snap.entry_dir(source, op, key)
    dest = target / op.folder(key)
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        src, dst = origin / name, dest / name
        payload = snap.artifact(src, files, op)
        stamp = src.lstat().st_mtime_ns
        if payload != src:
            # The reader accepts only a same-group Triton alias. Its regular
            # sibling is independently copied and checked below.
            _check(files[payload.name] == expected, "bad alias checksum")
            dst.symlink_to(payload.name)
        else:
            digest = hashlib.sha256()
            with src.open("rb") as inp, dst.open("xb") as out:
                for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                    digest.update(chunk)
                    out.write(chunk)
            _check(digest.hexdigest() == expected, "seed checksum mismatch")
            dst.chmod(0o444)
        os.utime(dst, ns=(stamp, stamp), follow_symlinks=False)


def _clone(op, src, store, entries, metadata, snap, writer):
    with writer.writer(store) as versions:
        pending = versions / ".building"
        target = pending / "cache"
        target.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(
                lambda key: _copy_group(snap, op, src, target, key, entries[key]),
                entries,
            ):
                pass
        for name, raw in metadata.items():
            file = pending / name
            file.write_bytes(raw)
            stamp = (src.parent / name).lstat().st_mtime_ns
            os.utime(file, ns=(stamp, stamp), follow_symlinks=False)
        snap.verify_links(target, entries, op)
        pending.rename(versions / REVISION)
        writer.select(store, REVISION)
        _check(snap.current(store) == REVISION, "failed to select baseline")


def seed(plan, pod, cache, snap, writer):
    """Never link a scratch inode to live storage or touch a live pointer."""
    try:
        roots = lab_roots(plan, pod)
        _check(plan["tier"] == "fast_sanity", "wrong tier")
        _check({op.name for op in roots} == set(OLD_MANIFEST_SHA), "wrong stores")
        inputs = {}
        for op, lab in roots.items():
            root = cache.operator_root(Path(plan["root"]), op)
            base = root / ".ci-runs" / plan["run"] / "fast_sanity"
            _check(lab == base / "bench", "unexpected scratch path")
            build = cache.runtime_build(op)
            source = cache.store_for(root, build, BOARD, op)
            store = cache.store_for(lab, build, BOARD, op)
            for path in (root, root / "v1", source, base, lab):
                _check(
                    snap.directory(path).resolve(strict=True) == path
                    and not os.access(path, os.W_OK),
                    "expected a read-only parent",
                )
            mount = snap.directory(lab / "v1")
            _check(
                mount.resolve(strict=True) == mount
                and os.access(mount, os.W_OK)
                and not mount.samefile(root / "v1")
                and not any(mount.iterdir()),
                "expected a fresh private mount",
            )
            src, entries = snap.manifest(source, REVISION, op)
            raw = snap.regular(src.parent / "manifest.json").read_bytes()
            _check(
                hashlib.sha256(raw).hexdigest() == OLD_MANIFEST_SHA[op.name]
                and json.loads(raw) == entries,
                "unexpected source manifest",
            )
            metadata = {"manifest.json": raw}
            if op is snap.Triton:
                metadata["links.json"] = snap.regular(
                    src.parent / "links.json"
                ).read_bytes()
            inputs[op] = (src, store, entries, metadata)
        for op, values in inputs.items():
            _clone(op, *values, snap, writer)
    except Exception as exc:
        raise RuntimeError(
            f"baseline isolation failed ({type(exc).__name__})"
        ) from None

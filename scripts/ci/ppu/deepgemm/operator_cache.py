# SPDX-License-Identifier: Apache-2.0
"""Restore private operator caches and collect immutable, per-operator deltas."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import operator_snapshot as snapshot

# Architectures probed eagerly by the current acompute SDK, even on a single
# board. This list only pre-creates directories. Native keys remain unrestricted.
RTC_CHIP_DIRS = ("PPU0010", "PPU0015", "PPU0017", "PPU0020")


def operators(names: str):
    result = names.split(",")
    if len(set(result)) != len(result) or any(
        n not in snapshot.OPERATORS for n in result
    ):
        raise ValueError("invalid operator selection")
    return [snapshot.OPERATORS[n] for n in result]


def operator_root(root, op):
    return root / op.name


def runtime_build(op):
    compiler = subprocess.check_output(
        ["hgcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
    )
    sdk = re.search(r"(?m)^Release version (\S+)", compiler)
    if not sdk:
        raise ValueError("unrecognized SAIL SDK build")
    library = version(op.package) if op.package else None
    fields = op.versions(sdk[1], library)
    if op is snapshot.FlashInfer:
        # The pinned image identifies the SDK headers and toolchain even
        # when a rebuild preserved package versions, paths and mtimes.
        fields = (*fields, os.environ["PPU_CI_FLASHINFER_IMAGE"])
    return "".join(f"{v}\n" for v in fields)


def store_for(root, build, board, op):
    fields = build.splitlines()
    image = fields.pop() if op is snapshot.FlashInfer and fields else None
    if len(fields) != (2 if op.package else 1):
        raise ValueError("unexpected operator build metadata")
    sdk, *libraries = fields
    return snapshot.namespace(
        root, sdk, libraries[0] if libraries else None, board, op, image=image
    )


def configure_rtc(private: Path):
    """Set the SDK's offline cache directory before any library is loaded."""
    cache = private / "cache"
    if not cache.is_absolute() or any(ch.isspace() for ch in str(cache)):
        raise ValueError("RTC needs an absolute path without whitespace")
    cache.mkdir(mode=0o700, exist_ok=True)
    snapshot.directory(cache)
    # Older SDKs treat a competing rank's successful mkdir (EEXIST) as
    # a failure and fall back to the SDK cache. Finish setup before launch,
    # including chips missing from a partially restored snapshot.
    for chip in RTC_CHIP_DIRS:
        folder = cache / chip
        folder.mkdir(mode=0o700, exist_ok=True)
        snapshot.directory(folder)
    config = private / "config"
    config.mkdir(mode=0o700)
    # acompute prefers ALIPPU_CONFIG_PATH, then cwd, then its library
    # directory. Preserve unrelated flags (including RTC_CACHE_ENABLE).
    search = []
    if original := os.environ.get("ALIPPU_CONFIG_PATH"):
        first = Path(original).absolute()
        search.append(first)
        for other in first.glob("*.cfg"):
            if other.name != "acompute.cfg" and other.is_file():
                (config / other.name).symlink_to(other)
    search.append(Path.cwd())
    search.extend(
        Path(p) for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p
    )
    if sdk := os.environ.get("PPU_SDK"):
        search.extend([Path(sdk) / "lib", Path(sdk) / "lib64"])
    flags = []
    for directory in search:
        src = directory / "acompute.cfg"
        if src.is_file():
            flags = [
                line
                for line in src.read_text().splitlines()
                if not re.match(r"^\s*RTC_CACHE_PATH\s*=", line)
            ]
            break
    flags.append(f"RTC_CACHE_PATH={cache}")
    (config / "acompute.cfg").write_text("\n".join(flags) + "\n")


def seed_shared(root, target, baseline, op):
    build = runtime_build(op)
    store = store_for(root, build, os.environ["PPU_CI_BOARD"], op)
    # Before the first publisher mount, only the read-only parent may exist.
    mount = root if os.path.lexists(root) else root.parent
    snapshot.directory(mount)
    if os.access(mount, os.W_OK) or os.access(store, os.W_OK):
        raise PermissionError("writable worker snapshot store")
    if not os.access(mount, os.R_OK | os.X_OK):
        raise PermissionError("unreadable worker snapshot store")
    entries = sorted(snapshot.restore_entries(store, target, op, allow_missing=True))
    # Retention can collect the revision before this worker finishes.
    baseline.mkdir(mode=0o700, parents=True)
    (baseline / "CURRENT").write_text("\n".join(entries))
    (baseline / "BUILD").write_text(build)
    print(f"{op.label} snapshot restored_keys={len(entries)}", flush=True)


def copy_delta_key(cache, pending, op, key, files):
    dest = pending / "cache" / op.folder(key)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        origin = snapshot.entry_dir(cache, op, key)
        for name in files:
            snapshot.copy_artifact(origin / name, dest / name, files, op)
        if op is snapshot.Triton:
            # Check child references on the staged copy before admitting a
            # group. The trusted publisher repeats this check independently.
            op.relocate(dest, None, files)
    except (ValueError, FileNotFoundError):
        # Native keys own their entire directory. Never remove a shared
        # chip directory (RTC) or mask storage and permission failures.
        if not issubclass(op, snapshot.DirectoryCache):
            raise
        shutil.rmtree(dest)
        return False
    return True


def export_delta(source, target, baseline, op):
    if not (baseline / "BUILD").is_file():
        return  # Failed or disabled restore. Never bootstrap from this run.
    build = snapshot.regular(baseline / "BUILD").read_text()
    if runtime_build(op) != build:
        raise ValueError("worker build changed during the run")
    previous = set((baseline / "CURRENT").read_text().splitlines())
    cache = source / "cache"
    if cache.is_symlink() or source.resolve() != source:
        raise ValueError("invalid private cache")
    added = {}
    if cache.exists():
        added = {
            k: files for k, files in op.scan(cache, strict=False) if k not in previous
        }
    if not added:
        print(f"{op.label} shared export_keys=0", flush=True)
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / "export"
        pending.mkdir()
        (pending / "BUILD").write_text(build)
        exported = sum(
            copy_delta_key(cache, pending, op, key, files)
            for key, files in added.items()
        )
        if skipped := len(added) - exported:
            print(f"{op.label} skipped {skipped} incomplete cache entries", flush=True)
        if exported:
            pending.rename(target)
    print(f"{op.label} shared export_keys={exported}", flush=True)


def export_store(source, root, board, op, *, image=None):
    if source.resolve() != source:
        raise ValueError("invalid export path")
    build = snapshot.regular(snapshot.directory(source) / "BUILD")
    if build.stat().st_size > 512:
        raise ValueError("oversize build metadata")
    metadata = build.read_text()
    if op is snapshot.FlashInfer and metadata.splitlines()[-1:] != [image]:
        raise ValueError("FlashInfer export does not match the verified runtime")
    return store_for(root, metadata, board, op)


def publish_shared(source, root, board, op):
    # Imported only on the trusted side. Never ship the writer to a worker.
    import publish_operator_snapshot as writer

    store = export_store(
        source, root, board, op, image=os.environ.get("PPU_CI_FLASHINFER_IMAGE")
    )
    revision = writer.publish(store, source, op)
    print(f"{op.label} publisher verified {revision}", flush=True)


def workspace(private, name):
    # In Pods each library has its own mount. Non-Pod callers still provide
    # one private parent with named children.
    if (private / "POD").is_file():
        return private.parent.parent / name / private.name
    return private / name


def baseline_dir(private, name):
    if (private / "POD").is_file():
        return workspace(private, name) / "baseline"
    return private / "baseline" / name


def export_dir(private, destination, name):
    if (private / "POD").is_file():
        root = private.parent.parent
        return root / name / destination.relative_to(root) / name
    return destination / name


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "export", "publish"))
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--skip-flashinfer", action="store_true")
    args = cli.parse_args()
    if args.action == "publish":
        # Compatibility path for callers without maintenance Pods.
        publish_shared(
            args.source / "deepgemm",
            operator_root(args.target, snapshot.DeepGEMM),
            os.environ["PPU_CI_BOARD"],
            snapshot.DeepGEMM,
        )
        return
    if args.action == "prepare":
        stage, private = args.source, args.target
        root = Path(snapshot.regular(stage / "ROOT").read_text().rstrip("\n"))
        names = snapshot.regular(stage / "OPERATORS").read_text().strip()
    else:
        private = args.source
        names = (private / "OPERATORS").read_text().strip()
    for op in operators(names):
        target = workspace(private, op.name)
        baseline = baseline_dir(private, op.name)
        try:
            if args.action == "prepare":
                target.mkdir(mode=0o700, parents=True, exist_ok=True)
                try:
                    seed_shared(operator_root(root, op), target, baseline, op)
                finally:
                    # Even a cold or failed restore must use private storage.
                    if op is snapshot.RTC:
                        configure_rtc(target)
                    elif issubclass(op, snapshot.DirectoryCache):
                        (target / "cache").mkdir(mode=0o700, exist_ok=True)
            else:
                if op is snapshot.FlashInfer and args.skip_flashinfer:
                    continue
                if (
                    op is snapshot.RTC
                    and not (target / "config/acompute.cfg").is_file()
                ):
                    continue
                export_delta(
                    target, export_dir(private, args.target, op.name), baseline, op
                )
        except (
            OSError,
            KeyError,
            PackageNotFoundError,
            subprocess.SubprocessError,
            ValueError,
            RuntimeError,
        ) as error:
            print(
                f"{op.label} snapshot {args.action} skipped ({type(error).__name__})",
                flush=True,
            )
    if args.action == "prepare":
        (private / "OPERATORS").write_text(names + "\n")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Reuse prefill kernels inside one Light Perf worker, after per-case restore."""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts/ci/ppu/deepgemm"))
from recipe_deepgemm_cache import artifacts, keys, read_keys
from recipe_deepgemm_usage import track_usage


def link_kernel(source, target, key):
    # The two case caches and the handoff live in private TMPDIR directories.
    # Links survive worker.sh cleanup without opening binaries under observation.
    try:
        files = artifacts(source, key)
    except (OSError, ValueError):
        # An incomplete compilation is a cache miss.
        return False
    directory = target / "cache" / key
    directory.mkdir(parents=True)
    try:
        for path in files:
            os.link(path, directory / path.name, follow_symlinks=False)
    except OSError:
        shutil.rmtree(directory)
        print("DeepGEMM prefill link unavailable. Compiling locally.")
        return False
    return True


def decode(cache, prefill, command):
    prefill_keys = keys(prefill)
    offered = prefill_keys - keys(cache)
    marker = os.environ.get("PPU_CI_DEEPGEMM_INCOMPLETE")
    # Older publishing workers cannot suppress an export after a lost trace.
    if not offered or (os.environ.get("PPU_CI_DEEPGEMM_HITS") and not marker):
        return subprocess.call(command)

    # Disable this case's export until its borrowed-kernel accounting is complete.
    if marker:
        try:
            Path(marker).touch(exist_ok=False)
        except OSError:
            print("DeepGEMM could not mark usage incomplete. Skipping prefill reuse.")
            return subprocess.call(command)
    borrowed = {key for key in offered if link_kernel(prefill, cache, key)}
    if borrowed:
        with tempfile.TemporaryDirectory() as tmp:
            hits = Path(tmp) / "hits.json"
            trace = io.StringIO()
            with contextlib.redirect_stdout(trace), track_usage(prefill, hits):
                status = subprocess.call(command)
            try:
                observed = read_keys(hits)
                if not observed <= prefill_keys:
                    raise ValueError("unknown prefill kernel in usage report")
                used = observed & borrowed
            except (OSError, ValueError):
                print(trace.getvalue(), end="")
                print("DeepGEMM borrowed-kernel usage report missing or invalid.")
                return status
        print(f"DeepGEMM prefill offered_keys={len(borrowed)} used_keys={len(used)}")
        for key in borrowed - used:
            shutil.rmtree(cache / "cache" / key)
    else:
        status = subprocess.call(command)
    if marker:
        try:
            Path(marker).unlink()
        except OSError:
            print("DeepGEMM could not clear the incomplete usage marker.")
    return status


def main(action, directory, command):
    # A failed per-case restore falls back to the node-local cache. Only
    # transfer kernels between the private directories created by worker.sh.
    cache_dir = os.environ.get("DG_JIT_CACHE_DIR")
    if not cache_dir or cache_dir != os.environ.get("SGLANG_DG_CACHE_DIR"):
        return subprocess.call(command)
    cache = Path(cache_dir)
    if action == "prefill":
        status = subprocess.call(command)
        if status == 0:
            directory.mkdir(mode=0o700)
            for key in keys(cache):
                link_kernel(cache, directory, key)
        return status
    if action == "decode" and directory.is_dir():
        return decode(cache, directory, command)
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:]))

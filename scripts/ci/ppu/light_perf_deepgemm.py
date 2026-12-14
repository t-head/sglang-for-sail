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

sys.path.insert(0, str(Path.cwd() / ".ppu-deepgemm-runtime"))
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
    borrowed = {
        key for key in keys(prefill) - keys(cache) if link_kernel(prefill, cache, key)
    }
    if not borrowed:
        return subprocess.call(command)

    # The outer worker already watches the decode snapshot. Watch the prefill
    # inodes separately so only borrowed kernels opened by decode become new
    # entries in its export. Never count them as hits on the previous run.
    with tempfile.TemporaryDirectory() as tmp:
        hits = Path(tmp) / "hits.json"
        trace = io.StringIO()
        with contextlib.redirect_stdout(trace), track_usage(prefill, hits):
            status = subprocess.call(command)
        if hits.exists():
            used = read_keys(hits) & borrowed
            print(
                f"DeepGEMM prefill offered_keys={len(borrowed)} used_keys={len(used)}"
            )
        else:
            print(trace.getvalue(), end="")
            used = set()
    for key in borrowed - used:
        shutil.rmtree(cache / "cache" / key)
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

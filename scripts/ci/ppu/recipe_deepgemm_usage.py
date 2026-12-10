# SPDX-License-Identifier: Apache-2.0
"""Observe opens of restored JIT binaries by all ranks of one Linux worker."""

import ctypes
import json
import os
import struct
from contextlib import contextmanager

from recipe_deepgemm_cache import artifacts, keys

IN_OPEN = 0x20
EVENT = struct.Struct("iIII")


def opened_keys(fd, watches):
    hits = set()
    while True:
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            return hits
        if not data:
            raise ValueError("incomplete kernel usage trace")
        offset = 0
        while offset < len(data):
            watch, mask, _, length = EVENT.unpack_from(data, offset)
            offset += EVENT.size + length
            # Queue overflow and invalidated watches also invalidate the
            # entire observation. An incomplete trace must never evict keys.
            if mask != IN_OPEN or watch not in watches:
                raise ValueError("lost kernel usage events")
            hits.add(watches[watch])


@contextmanager
def track_usage(cache, output):
    # Watch only binaries already present, after the private copy and before
    # starting the server. New keys are identified separately at export.
    fd = None
    watches = {}
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        for key in keys(cache):
            binary = artifacts(cache, key)[1]
            wd = libc.inotify_add_watch(fd, os.fsencode(binary), IN_OPEN)
            if wd < 0 or wd in watches:
                raise ValueError("cannot monitor restored kernel")
            watches[wd] = key
    except (AttributeError, OSError, ValueError):
        if fd is not None and fd >= 0:
            os.close(fd)
        print("DeepGEMM usage tracking unavailable. Keeping the previous snapshot.")
        yield
        return

    try:
        yield
    finally:
        try:
            hits = opened_keys(fd, watches)
            output.write_text(json.dumps(sorted(hits)))
            print(f"DeepGEMM seed used_restored_keys={len(hits)}")
        except (OSError, ValueError, struct.error):
            print("Incomplete DeepGEMM usage trace. Keeping the previous snapshot.")
        finally:
            os.close(fd)

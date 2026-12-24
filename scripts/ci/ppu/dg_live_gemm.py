# SPDX-License-Identifier: Apache-2.0
"""Measure actual loaded keys and check every FP8 result against the CPU."""

import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))
JIT = Path(os.environ["DG_JIT_CACHE_DIR"])
if (
    not JIT.is_relative_to(Path("/dg-case-output") / sys.argv[1] / "jit")
    or JIT.resolve() != JIT
):
    raise RuntimeError("expected private JIT")
sys.path.insert(0, str(ROOT / ".ppu-deepgemm-runtime"))
from recipe_deepgemm_cache import keys, runtime_build  # noqa: E402

case, index, output, shapes = sys.argv[1:]
output = Path(output)
torch.cuda.set_device(int(index))
torch.manual_seed(902)
device = torch.cuda.get_device_properties(int(index))
if device.name != "ZW-M890P":
    raise RuntimeError("wrong device")
from sglang.srt.layers.deep_gemm_wrapper import gemm_nt_f8f8bf16 as gemm  # noqa: E402

if (
    not Path(sys.modules[gemm.__module__].__file__)
    .resolve()
    .is_relative_to(ROOT / "python")
):
    raise RuntimeError("release source was not loaded")
before = keys(JIT)
lib = ctypes.CDLL(None, use_errno=True)
fd = lib.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
if fd < 0:
    raise RuntimeError("inotify unavailable")
watches = {}
for key in before:
    wd = lib.inotify_add_watch(
        fd, os.fsencode(JIT / "cache" / key), 0x20 | 0x8 | 0x80 | 0x200 | 0x2
    )
    if wd < 0:
        raise RuntimeError("watch failed")
    watches[wd] = key


def loads():
    opened = set()
    while True:
        try:
            buf = os.read(fd, 65536)
        except BlockingIOError:
            return opened
        pos = 0
        while pos < len(buf):
            wd, flags, _, size = struct.unpack_from("iIII", buf, pos)
            name = buf[pos + 16 : pos + 16 + size].split(b"\0")[0]
            pos += 16 + size
            if flags & 0x4000 or (wd in watches and flags & (0x8 | 0x80 | 0x200 | 0x2)):
                raise RuntimeError("incomplete observation or modified restored key")
            if (
                wd in watches
                and flags & 0x20
                and name in (b"kernel.cubin", b"kernel.hgbin")
            ):
                opened.add(watches[wd])


rows = []
for m, n in json.loads(shapes):
    a = torch.randint(-2, 3, (m, 512), dtype=torch.float32)
    b = torch.randint(-2, 3, (n, 512), dtype=torch.float32)
    ref = (a @ b.T).bfloat16().float()
    x = (a.cuda().to(torch.float8_e4m3fn), torch.ones(4, m, device="cuda").T)
    y = (b.cuda().to(torch.float8_e4m3fn), torch.ones(n // 128, 4, device="cuda"))
    out = torch.full((m, n), -1000.0, device="cuda", dtype=torch.bfloat16)
    prior = keys(JIT)
    torch.cuda.synchronize()
    started = time.monotonic()
    gemm(x, y, out)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    error = (out.float().cpu() - ref).abs().max().item()
    opened = loads()
    added = keys(JIT) - prior
    if error != 0 or len(opened) + len(added) != 1:
        raise RuntimeError("unverified numerics or ambiguous JIT key")
    rows.append(
        dict(
            shape=[m, n],
            seconds=elapsed,
            error=error,
            key=next(iter(added or opened)),
            hit=bool(opened),
        )
    )
os.close(fd)
report = dict(case=case, build=runtime_build(), restored=len(before), rows=rows)
(output / (case + ".json")).write_text(json.dumps(report))

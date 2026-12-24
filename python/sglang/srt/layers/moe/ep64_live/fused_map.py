"""Single-pass E448 map. JIT only during eager warmup. No MoE ABI or weight changes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_kernel(
    Ids, Lut, W, Sid, Sw, N: tl.constexpr, SNAP: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < N * 6
    raw = tl.load(Ids + i, mask=live, other=-1)
    # Check signed 64-bit bounds BEFORE narrowing. Column 448 is the sentinel.
    good = (raw >= 0) & (raw < 448)
    col = tl.where(good, raw, 448).to(tl.int32)
    sub = ((i // 6) % 256) * 449 + col
    dst = tl.load(Lut + sub, mask=live, other=-1)
    if SNAP:
        w = tl.load(W + i, mask=live, other=0.0)
        bounded = tl.where(raw < -1, -1, tl.where(raw > 448, 448, raw))
        tl.store(Sid + i, bounded, mask=live)
        tl.store(Sw + i, w, mask=live)
    tl.store(Ids + i, dst, mask=live)


_ready = set()


def run(ids, lut, w, sid, sw, verify=False):
    n = ids.size(0)
    snap = n == 256
    if n not in (32, 64, 128, 256, 512, 1024):
        raise RuntimeError("EP64 fused map graph width")
    values = [
        (ids, (n, 6), torch.int64),
        (lut, (256, 449), torch.int64),
        (w, (n, 6), torch.float32),
        (sid, (256, 6), torch.int64),
        (sw, (256, 6), torch.float32),
    ]
    for x, shape, dtype in values:
        if not (
            x.shape == shape
            and x.dtype == dtype
            and x.is_contiguous()
            and x.device == ids.device
            and x.is_cuda
            and x.data_ptr() % 16 == 0
        ):
            raise RuntimeError("EP64 fused map layout")
    ranges = sorted(
        (x.data_ptr(), x.data_ptr() + x.numel() * x.element_size())
        for x, _, _ in values
    )
    if any(x[1] > y[0] for x, y in zip(ranges, ranges[1:])):
        raise RuntimeError("EP64 fused map alias")
    key = (ids.device, n)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and (key not in _ready or verify):
        raise RuntimeError("EP64 fused map needs eager verification before capture")
    test = key not in _ready or verify
    if test:
        original = ids.clone()
        if snap:
            saved = w.clone()
        row = torch.arange(n, device=ids.device)[:, None] % 256
        expected = lut[row, original.clamp(-1, 448)]
    _map_kernel[(triton.cdiv(n * 6, 128),)](
        ids, lut, w, sid, sw, n, snap, 128, num_warps=1
    )
    if test:
        if not torch.equal(ids, expected):
            raise RuntimeError("EP64 fused map disagrees with aten")
        if snap and (
            not torch.equal(sid, original.clamp(-1, 448))
            or not torch.equal(sw.view(torch.int32), saved.view(torch.int32))
        ):
            raise RuntimeError("EP64 fused map snapshot mismatch")
        _ready.add(key)

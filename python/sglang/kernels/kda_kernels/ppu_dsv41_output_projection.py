"""Single cooperative output projection retaining the original FP32 row scale.

PPU-only, M1..32, FP8 row/channel scales. The runtime owns one workspace per
stream and shape. The bounded rendezvous records a sticky failure flag; tests
must check it after synchronization. This default-off prototype is not a
production-wide replacement.
"""

import ctypes

import torch
import triton
import triton.language as tl


@triton.jit
def _rendezvous(C, P: tl.constexpr):
    pid = tl.program_id(0)
    tl.debug_barrier()
    epoch = tl.atomic_add(C + 1 + pid, 1, sem="relaxed", scope="gpu")
    end = (epoch + 1) * P
    current = tl.atomic_add(C, 1, sem="acq_rel", scope="gpu") + 1
    spins = 0
    while (current < end) & (spins < 200000):
        current = tl.load(C, volatile=True, cache_modifier=".cv")
        spins += 1
    if current >= end:
        current = tl.atomic_add(C, 0, sem="acquire", scope="gpu")
    tl.debug_barrier()
    if current < end:
        tl.atomic_xchg(C + P + 1, 1)
    return current >= end


LAST_KERNEL = None
_checked = set()


@triton.jit
def _a(
    tile,
    mi,
    X,
    SX,
    A,
    SA,
    MID,
    MAX,
    M: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
):
    group = tile // (R // 64)
    rows = mi * 32 + tl.arange(0, 32)
    cols = tile % (R // 64) * 64 + tl.arange(0, 64)
    acc = tl.full((32, 64), 0.0, tl.float32)
    for i in range(K // 128):
        kk = i * 128 + tl.arange(0, 128)
        x = tl.load(
            X + rows[:, None].to(tl.int64) * G * K + group * K + kk[None, :],
            rows[:, None] < M,
            other=0.0,
        )
        a = tl.load(
            A
            + group * R * K
            + kk[:, None] // 64 * R * 64
            + cols[None, :] * 64
            + kk[:, None] % 64
        )
        acc = tl.dot(x, a, acc, max_num_imprecise_acc=0)
    sx = tl.load(SX + rows * G + group, rows < M, other=0.0)
    sa = tl.load(SA + group * R + cols)
    mid = (acc * (sx[:, None] * sa[None, :])).to(tl.bfloat16)
    tl.store(
        MID + rows[:, None].to(tl.int64) * G * R + group * R + cols[None, :],
        mid,
        rows[:, None] < M,
    )
    mx = tl.max(tl.abs(mid.to(tl.float32)), 1)
    tl.store(MAX + tile * M + rows, mx, rows < M)


@triton.jit
def _quant(
    mi, ni, MID, MAX, Q, SF, M: tl.constexpr, K: tl.constexpr, MAX_N: tl.constexpr
):
    rows = mi + tl.arange(0, 1)
    cols = ni * 2048 + tl.arange(0, 2048)
    ss = tl.arange(0, MAX_N)
    mx = tl.load(
        MAX + ss[None, :] * M + rows[:, None],
        (rows[:, None] < M) & (ss[None, :] < K // 64),
        other=0.0,
    )
    scale = tl.max(mx, 1) * (1.0 / 448.0)
    inv = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    v = tl.load(
        MID + rows[:, None].to(tl.int64) * K + cols[None, :],
        (rows[:, None] < M) & (cols[None, :] < K),
        other=0.0,
    )
    q = tl.minimum(448.0, tl.maximum(-448.0, v.to(tl.float32) * inv[:, None])).to(
        tl.float8e4nv
    )
    tl.store(
        Q + cols[None, :] // 128 * M * 128 + rows[:, None] * 128 + cols[None, :] % 128,
        q,
        (rows[:, None] < M) & (cols[None, :] < K),
    )
    if ni == 0:
        tl.store(SF + rows, scale, rows < M)


@triton.jit
def _b(
    mi,
    ni,
    part,
    Q,
    SF,
    W,
    WS,
    TMP,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    BK: tl.constexpr,
):
    rows = mi * 32 + tl.arange(0, 32)
    cols = ni * BN + tl.arange(0, BN)
    acc = tl.full((32, BN), 0.0, tl.float32)
    for j in range(part * (K // BK) // SPLIT, (part + 1) * (K // BK) // SPLIT):
        kk = j * BK + tl.arange(0, BK)
        q = tl.load(
            Q + kk[None, :] // 128 * M * 128 + rows[:, None] * 128 + kk[None, :] % 128,
            rows[:, None] < M,
            other=0.0,
        )
        w = tl.load(
            W + kk[:, None] // 128 * N * 128 + cols[None, :] * 128 + kk[:, None] % 128,
            cols[None, :] < N,
            other=0.0,
        )
        acc = tl.dot(q, w, acc, max_num_imprecise_acc=0)
    scale = tl.load(SF + rows, rows < M, other=0.0)
    ws = tl.load(WS + cols, cols < N, other=0.0)
    tl.store(
        TMP + part * M * N + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc * (scale[:, None] * ws[None, :]),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _fused_balast(
    X,
    SX,
    A,
    SA,
    W,
    WS,
    Y,
    MID,
    MAX,
    Q,
    SF,
    C,
    TMP,
    DONE,
    M: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MAX_N: tl.constexpr,
    REDUCE_S: tl.constexpr,
):
    pid = tl.program_id(0)
    nm: tl.constexpr = (M + 31) // 32
    na: tl.constexpr = G * R // 64
    for wave in tl.range((nm * na + P - 1) // P, loop_unroll_factor=1):
        t = pid + wave * P
        if t < nm * na:
            _a(t % na, t // na, X, SX, A, SA, MID, MAX, M, G, K, R)
    ready = _rendezvous(C, P)
    if ready:
        nq: tl.constexpr = tl.cdiv(G * R, 2048)
        for wave in tl.range((M * nq + P - 1) // P, loop_unroll_factor=1):
            t = pid + wave * P
            if t < M * nq:
                _quant(t // nq, t % nq, MID, MAX, Q, SF, M, G * R, MAX_N)
    qready = _rendezvous(C, P)
    if qready:
        nb: tl.constexpr = (H + BN - 1) // BN
        for wave in tl.range((nm * nb * SPLIT + P - 1) // P, loop_unroll_factor=1):
            t = pid + wave * P
            if t < nm * nb * SPLIT:
                _b(
                    t // (nb * SPLIT),
                    t // SPLIT % nb,
                    t % SPLIT,
                    Q,
                    SF,
                    W,
                    WS,
                    TMP,
                    M,
                    H,
                    G * R,
                    BN,
                    SPLIT,
                    BK,
                )
                tl.debug_barrier()
                mi = t // (nb * SPLIT)
                ni = t // SPLIT % nb
                done = tl.atomic_add(DONE + mi * nb + ni, 1, sem="acq_rel", scope="gpu")
                if done == SPLIT - 1:
                    rr = mi * 32 + tl.arange(0, 32)
                    cc = ni * BN + tl.arange(0, BN)
                    result = tl.full((32, BN), 0.0, tl.float32)
                    for sp in tl.static_range(SPLIT):
                        result += tl.load(
                            TMP
                            + sp * M * H
                            + rr[:, None].to(tl.int64) * H
                            + cc[None, :],
                            (rr[:, None] < M) & (cc[None, :] < H),
                            other=0.0,
                        )
                    tl.store(
                        Y + rr[:, None].to(tl.int64) * H + cc[None, :],
                        result,
                        (rr[:, None] < M) & (cc[None, :] < H),
                    )
                    tl.debug_barrier()
                    tl.atomic_xchg(DONE + mi * nb + ni, 0, sem="release", scope="gpu")


def project(x, sx, a, sa, b, sb, work):
    global LAST_KERNEL
    m, g, k = x.shape
    ag, r, ak = a.shape
    h, gr = b.shape
    assert 1 <= m <= 32 and (g, k, r, h) == (8, 4096, 1024, 5120)
    y, q, sf, c, tmp, ap, bp, mid, mx, done = work
    p = c.numel() - 2
    split = tmp.shape[0]
    bn = 128
    bk = 128
    assert (ag, ak, gr) == (g, k, g * r)
    assert k % 128 == 0 and r % 64 == 0 and gr % bk == 0
    assert (
        split in (1, 2, 3, 4, 5, 6, 8, 16)
        and bn in (64, 128, 256)
        and bk in (64, 128, 256)
    )
    assert sx.shape == (m, g) and sa.shape == (g, r) and sb.shape == (h,)
    assert all(
        t.is_contiguous() and t.device == x.device for t in (x, sx, a, sa, b, sb, *work)
    )
    assert all(t.dtype == torch.float8_e4m3fn for t in (x, a, b, q, ap, bp))
    assert all(t.dtype == torch.float32 for t in (sx, sa, sb, sf, tmp, mx))
    assert ap._source == (a.data_ptr(), a._version) and bp._source == (
        b.data_ptr(),
        b._version,
    )
    if not m:
        return y
    args = (
        x,
        sx,
        ap,
        sa,
        bp,
        sb,
        y,
        mid,
        mx,
        q,
        sf,
        c,
        tmp,
        done,
        m,
        g,
        k,
        r,
        h,
        p,
        split,
        bn,
        bk,
        triton.next_power_of_2(gr // 64),
        triton.next_power_of_2(split),
    )
    opts = dict(
        enable_fp_fusion=False, launch_cooperative_grid=True, num_warps=4, num_stages=3
    )
    key = (x.device, *args[14:], *opts.values())
    if key not in _checked:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up this shape before capture")
        kernel = _fused_balast.warmup(*args, grid=(p,), **opts)
        kernel._init_handles()
        active = ctypes.c_int()
        rc = ctypes.CDLL("libhggc.so").hgOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(active),
            ctypes.c_void_p(kernel.function),
            ctypes.c_int(kernel.metadata.num_warps * 32),
            ctypes.c_size_t(kernel.metadata.shared),
        )
        if (
            rc
            or p
            > torch.cuda.get_device_properties(x.device).multi_processor_count
            * active.value
        ):
            raise RuntimeError(
                f"Cooperative grid exceeds resident capacity: p={p}, active_per_sm={active.value}, regs={kernel.n_regs}, shared={kernel.metadata.shared}, rc={rc}"
            )
        _checked.add(key)
    LAST_KERNEL = _fused_balast[(p,)](*args, **opts)
    return y

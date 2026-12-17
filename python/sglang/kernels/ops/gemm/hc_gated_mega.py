"""PPU single-launch combine/RMS, down/gate, split-K reduction and mix-up."""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

logger = logging.getLogger(__name__)

# A capture-time fallback is otherwise silent: the graph simply contains the
# split-kernel path instead. Log once per (reason, row count).
_fallback_logged: set = set()


@lru_cache(maxsize=1)
def _log_fused_gated_hc_once() -> None:
    logger.info("Fused Gated HC active (Triton single-launch).")


def _log_capture_fallback(reason: str, rows: int) -> None:
    key = (reason, rows)
    if key in _fallback_logged:
        return
    _fallback_logged.add(key)
    logger.warning(
        "gated-HC mega kernel unavailable during CUDA graph capture (%s, rows=%d); "
        "falling back to the split-kernel path for this shape",
        reason,
        rows,
    )


@triton.jit
def _mega_wait(counter, ready, end):
    while ready != end:
        ready = tl.atomic_add(counter, 0, sem="acquire", scope="gpu").to(tl.uint32)


@triton.jit
def _down(
    X,
    WD,
    WG,
    P,
    A,
    G,
    S,
    logical,
    ticket,
    epoch,
    M: tl.constexpr,
    BM: tl.constexpr,
    SK: tl.constexpr,
    DEPTH: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
):
    tile = logical % 6
    split = logical // 6
    chunk: tl.constexpr = 10240 // SK
    row = tl.arange(0, BM)
    k = tl.arange(0, 64)
    n = tl.arange(0, 64)
    valid_n = tile * 64 + n < 324
    xp = X + row[:, None] * 10240 + split * chunk + k[None, :]
    columns = tl.where(tile < 5, tile * 64 + n, n)
    weight = (
        tl.where(tile < 5, WD, WG)
        + columns[None, :] * 10240
        + split * chunk
        + k[:, None]
    )
    _mega_wait(S, ticket, epoch)
    acc = tl.zeros((BM, 64), tl.float32)
    for step in tl.range(chunk // 64, num_stages=DEPTH):
        if M == BM:
            block = tl.make_block_ptr(
                X,
                (BM, 10240),
                (10240, 1),
                (0, split * chunk + step * 64),
                (BM, 64),
                (1, 0),
            )
            a = tl.aiu_load(block)
        else:
            a = tl.load(xp + step * 64, row[:, None] < M, 0, cache_modifier=".cg")
        w = tl.load(
            weight + step * 64,
            valid_n[None, :],
            0,
            cache_modifier=".cg",
            eviction_policy="evict_first",
        )
        acc = tl.dot(a, w, acc)
    packed_row = (tile * SK + split) * BM + row
    tl.store(
        P + packed_row[:, None] * 64 + n[None, :],
        acc,
        (row[:, None] < M) & valid_n[None, :],
        cache_modifier=".cg",
    )
    tl.debug_barrier()
    done = S + (1 + tile) * STATE_STRIDE
    # Each split-K CTA reduces its slice of rows after all partials are ready.
    serial = tl.atomic_add(done, 1, sem="acq_rel", scope="gpu").to(tl.uint32)
    finished = (serial & (0xFFFFFFFF ^ (SK - 1))) + SK
    _mega_wait(done, serial + 1, finished)
    width: tl.constexpr = BM // SK
    span: tl.constexpr = max(width * 64, 1024)
    items = tl.arange(0, span)
    m = split * width + items // 64
    n_local = items % 64
    col = tile * 64 + n_local
    active = (items < width * 64) & (m < M) & (col < 324)
    s = tl.arange(0, SK)
    packed_m = (tile * SK + s[:, None]) * BM + m[None, :]
    offsets = packed_m * 64 + n_local[None, :]
    total = tl.sum(
        tl.load(P + offsets, active[None, :], 0, cache_modifier=".cg"), axis=0
    )
    if tile < 5:
        rounded = (
            (total.to(tl.bfloat16).to(tl.float32) * 0.25).to(tl.bfloat16).to(tl.float32)
        )
        tl.store(
            A + m * 320 + col,
            (rounded * tl.sigmoid(rounded)).to(tl.bfloat16),
            active,
            cache_modifier=".cg",
        )
        tl.debug_barrier()
        count = tl.where((tile == 0) & (split == 0), 513 - 5 * SK, 1)
        tl.atomic_add(S + 7 * STATE_STRIDE, count, sem="acq_rel", scope="gpu")
    else:
        tl.store(G + m * 4 + n_local, 2 * tl.sigmoid(total * 0.25), active)


@triton.jit
def _logical_down(pid, SK: tl.constexpr):
    if SK == 16:
        lane = pid % 39
        wave = pid // 39
        if lane < 18:
            split = lane // 2
            tile = (lane % 2) * 3 + wave
            logical = split * 6 + tile
        else:
            if wave < 2:
                split = 9 + (lane - 18) // 3
                tile = ((lane - 18) % 3) * 2 + wave
                logical = split * 6 + tile
            else:
                logical = 96 + lane - 18
    else:
        logical = tl.where(pid < 78, (pid % 39) * 2 + pid // 39, pid)
    return logical


@triton.jit
def _tail_order(pid):
    lane = pid % 39
    stage = pid // 39
    return tl.where(stage == 1, 39 + (lane + 39 - 18) % 39, pid)


@triton.jit
def _norm_pairs(u, BATCH: tl.constexpr):
    even, odd = tl.split(tl.reshape(u, (BATCH * 256, 4, 2)))
    pairs = even * even + odd * odd
    first, second = tl.split(tl.reshape(pairs, (BATCH * 256, 2, 2)))
    p0, p2 = tl.split(first)
    p1, p3 = tl.split(second)
    return p0, p1, p2, p3


@triton.jit
def _warp_norm(B, RES, OLD_G, W, U, X, task, BATCH: tl.constexpr, SPREAD: tl.constexpr):
    rows: tl.constexpr = BATCH * 8
    rounds: tl.constexpr = 8 // SPREAD
    group = tl.arange(0, rows)
    branch = (group // SPREAD) % BATCH
    logical_warp = (group // (BATCH * SPREAD)) * SPREAD + group % SPREAD
    segment = logical_warp[:, None] * 256 + tl.arange(0, 256)[None, :]
    valid = logical_warp[:, None] < 5
    tasks = task * BATCH + branch
    offsets = tasks[:, None] * 2560 + segment
    base = B + (task // (4 // BATCH)) * 2560
    wt = W + (tasks % 4)[:, None] * 2560 + segment
    gates = tl.load(OLD_G + tasks)
    r0 = tl.load(RES + offsets, valid, 0).to(tl.float32)
    r1 = tl.load(RES + offsets + 1280, valid, 0).to(tl.float32)
    b0 = tl.load(base + segment, valid, 0).to(tl.float32)
    b1 = tl.load(base + segment + 1280, valid, 0).to(tl.float32)
    u0 = tl.fma(b0, gates[:, None], r0).to(tl.bfloat16)
    u1 = tl.fma(b1, gates[:, None], r1).to(tl.bfloat16)
    tl.store(U + offsets, u0, valid, cache_modifier=".cg")
    tl.store(U + offsets + 1280, u1, valid, cache_modifier=".cg")
    u0_f = u0.to(tl.float32)
    u1_f = u1.to(tl.float32)
    p0, p1, p2, p3 = _norm_pairs(u0_f, BATCH)
    p4, p5, p6, p7 = _norm_pairs(u1_f, BATCH)
    sums = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7
    warp_sums = tl.sum(tl.reshape(sums, (rows, 32)), axis=1)
    phases = tl.reshape(warp_sums, (rounds, BATCH, SPREAD))
    warped = tl.reshape(tl.permute(phases, (1, 0, 2)), (BATCH, 8))
    for power in tl.static_range(2, -1, -1):
        piece = tl.reshape(warped, (BATCH, 2, 1 << power))
        low, high = tl.split(tl.permute(piece, (0, 2, 1)))
        warped = low + high
    total = tl.reshape(warped, (BATCH,))
    w0 = tl.load(wt, valid, 0)
    w1 = tl.load(wt + 1280, valid, 0)
    q = total * (1.0 / 2560)
    e = tl.fma(-q, 2560.0, total)
    mean = tl.fma(e, 1.0 / 2560, q)
    inv = tl.rsqrt(mean + 1e-6)
    by_group = tl.broadcast_to(inv[None, :, None], (rounds, BATCH, SPREAD))
    by_group = tl.reshape(by_group, (rows, 1))
    x0 = (u0_f * by_group * (1.0 + w0.to(tl.float32))).to(tl.bfloat16)
    x1 = (u1_f * by_group * (1.0 + w1.to(tl.float32))).to(tl.bfloat16)
    tl.store(X + offsets, x0, valid, cache_modifier=".cg")
    tl.store(X + offsets + 1280, x1, valid, cache_modifier=".cg")


@triton.jit
def _norm_tail(B, R, G0, WN, U, X, pid, M: tl.constexpr, CTAS: tl.constexpr):
    if M > CTAS:
        items: tl.constexpr = (M - CTAS) * 4
        tl.static_assert(items <= CTAS, "RMS tail can assign one item per CTA")
        rank = _tail_order(pid)
        if rank < items:
            _warp_norm(B, R, G0, WN, U, X, CTAS * 4 + rank, 1, 8)


@triton.jit
def _activation(A, m, step, M: tl.constexpr, BM: tl.constexpr):
    start = step * 32
    if M == BM:
        block = tl.make_block_ptr(A, (BM, 320), (320, 1), (0, start), (BM, 32), (1, 0))
        act = tl.aiu_load(block)
    else:
        k = tl.arange(0, 32)
        offsets = m[:, None] * 320 + start + k[None, :]
        act = tl.load(A + offsets, m[:, None] < M, 0, cache_modifier=".cg")
    return act


@triton.jit
def _mega_sigmoid(value):
    rounded = value.to(tl.bfloat16).to(tl.float32)
    return libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-rounded))


@triton.jit
def _read_page(W, tile, step):
    base = W + tile * 128 * 320 + step * 4096
    n = tl.arange(0, 128)
    k = tl.arange(0, 32)
    return tl.load(base + n[None, :] * 32 + k[:, None], cache_modifier=".cg")


@triton.jit
def _unpack_four(v, BM: tl.constexpr):
    even, odd = tl.split(tl.reshape(v, (BM, 2, 32, 2)))
    even = tl.permute(even, (0, 2, 1))
    odd = tl.permute(odd, (0, 2, 1))
    a0, a2 = tl.split(even)
    a1, a3 = tl.split(odd)
    return a0, a1, a2, a3


@triton.jit
def _wait(counter, epoch):
    initial = tl.atomic_add(counter, 0, sem="acquire", scope="gpu").to(tl.uint32)
    _mega_wait(counter, initial, epoch)


@triton.jit
def _up(
    A,
    W,
    X,
    Y,
    S,
    epoch,
    tile,
    M: tl.constexpr,
    BM: tl.constexpr,
    DEPTH: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
):
    m = tl.arange(0, BM)
    j = tile * 32 + tl.arange(0, 32)
    _wait(S + 7 * STATE_STRIDE, epoch)
    acc = tl.zeros((BM, 128), tl.float32)
    for step in tl.range(0, 10, num_stages=DEPTH):
        b = _read_page(W, tile, step)
        acc = tl.dot(_activation(A, m, step, M, BM), b, acc)
    p0, p1, p2, p3 = _unpack_four(acc, BM)
    x = X + m[:, None] * 10240 + j[None, :]
    valid = m[:, None] < M
    s0 = _mega_sigmoid(p0)
    s1 = _mega_sigmoid(p1)
    s2 = _mega_sigmoid(p2)
    s3 = _mega_sigmoid(p3)
    x0 = tl.load(x, valid, 0, cache_modifier=".cg").to(tl.float32)
    x1 = tl.load(x + 2560, valid, 0, cache_modifier=".cg").to(tl.float32)
    x2 = tl.load(x + 5120, valid, 0, cache_modifier=".cg").to(tl.float32)
    x3 = tl.load(x + 7680, valid, 0, cache_modifier=".cg").to(tl.float32)
    out = tl.fma(s0, x0, s1 * x1)
    out = tl.fma(s2, x2, out)
    out = tl.fma(s3, x3, out)
    tl.store(Y + m[:, None] * 2560 + j[None, :], out * 0.25, m[:, None] < M)


@triton.jit
def fused_gated_hc(
    B,
    R,
    G0,
    WN,
    WD,
    WG,
    WU,
    U,
    X,
    P,
    A,
    G,
    Y,
    S,
    M: tl.constexpr,
    BM: tl.constexpr,
    SK: tl.constexpr,
    DOWN_DEPTH: tl.constexpr,
    UP_DEPTH: tl.constexpr,
    CTAS: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    _norm_tail(B, R, G0, WN, U, X, pid, M, CTAS)
    if pid < M:
        _warp_norm(B, R, G0, WN, U, X, pid, 4, 2)
    tl.debug_barrier()
    count = 512 // CTAS + (pid < 512 % CTAS).to(tl.int32)
    serial = tl.atomic_add(S, count, sem="acq_rel", scope="gpu").to(tl.uint32)
    epoch = (serial & 0xFFFFFE00) + tl.full((), 512, tl.uint32)
    logical = _logical_down(pid, SK)
    if logical < SK * 6:
        _down(
            X,
            WD,
            WG,
            P,
            A,
            G,
            S,
            logical,
            serial + count.to(tl.uint32),
            epoch,
            M,
            BM,
            SK,
            DOWN_DEPTH,
            STATE_STRIDE,
        )
    if pid < 80:
        up_tile = (pid % 8) * 10 + pid // 8
        _up(A, WU, X, Y, S, epoch, up_tile, M, BM, UP_DEPTH, STATE_STRIDE)


@triton.jit
def _apply_prepared_gates(
    Block,
    Residual,
    Gates,
    Out,
    block_stride_m,
    block_stride_h,
    residual_stride_m,
    residual_stride_h,
    HC: tl.constexpr,
    H: tl.constexpr,
    TILE: tl.constexpr,
):
    row_branch = tl.program_id(1)
    row = row_branch // HC
    branch = row_branch % HC
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = col < H
    gate = tl.load(Gates + row_branch)
    block = tl.load(
        Block + row * block_stride_m + col * block_stride_h, mask, other=0
    ).to(tl.float32)
    residual = tl.load(
        Residual + row * residual_stride_m + (branch * H + col) * residual_stride_h,
        mask,
        other=0,
    ).to(tl.float32)
    tl.store(Out + row_branch * H + col, tl.fma(block, gate, residual), mask)


def apply_prepared_gates(
    block: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor
) -> torch.Tensor:
    """Combine using the contiguous FP32 gates produced by Gated HC Mega."""
    rows, hidden = block.shape
    hc = gates.shape[1]
    out = torch.empty_like(residual, memory_format=torch.contiguous_format)
    tile = 256
    _apply_prepared_gates[(triton.cdiv(hidden, tile), rows * hc)](
        block,
        residual,
        gates,
        out,
        *block.stride(),
        *residual.stride(),
        hc,
        hidden,
        tile,
    )
    return out


@lru_cache(maxsize=None)
def gated_hc_device_supported(device_index: int) -> bool:
    """Check the SM89 and 39-SM limits of the cooperative kernel."""
    properties = torch.cuda.get_device_properties(device_index)
    return (properties.major, properties.minor) == (
        8,
        9,
    ) and properties.multi_processor_count == 39


def run_gated_hc(block, residual, old_gates, norm, down, gate, up, owner, *, workspace):
    """Combine and mix 1–128 rows on PPU SM89 (39 SMs).

    The fused path uses BF16, four 2560-wide residuals, and mix rank 320.
    The caller supplies a workspace reserved for the launch stream.
    Return None for unsupported inputs or a cold CUDA graph capture.
    """
    if block.ndim != 2:
        return None
    rows = block.shape[0]
    if (
        not block.is_cuda
        or not 1 <= rows <= 128
        or block.shape[1] != 2560
        or residual.shape != (rows, 10240)
        or old_gates.shape != (rows, 4)
        or old_gates.dtype != torch.float32
        or norm.shape != (10240,)
        or down.shape != (320, 10240)
        or gate.shape != (4, 10240)
        or up.shape != (10240, 320)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not gated_hc_device_supported(block.device.index)
        or any(
            value.dtype != torch.bfloat16
            or value.device != block.device
            or not value.is_contiguous()
            for value in (block, residual, norm, down, gate, up)
        )
        or old_gates.device != block.device
        or not old_gates.is_contiguous()
    ):
        return None

    version = None if up.is_inference() else up._version
    cached = getattr(owner, "_mega_packed_up", None)
    if cached is not None and cached[0] is up and cached[1] == version:
        packed = cached[2]
    elif torch.cuda.is_current_stream_capturing():
        _log_capture_fallback("packed up-projection weights not warmed up", rows)
        return None
    else:
        packed = up.view(2, 2, 80, 32, 10, 32).permute(2, 4, 0, 3, 1, 5).contiguous()
        owner._mega_packed_up = (up, version, packed)

    if workspace is None:
        _log_capture_fallback("workspace not warmed up on this stream", rows)
        return None

    partials, activation, counters = workspace
    updated = torch.empty_like(residual)
    normed = torch.empty_like(residual)
    gates = torch.empty_like(old_gates)
    mixed = torch.empty_like(block)
    fused_gated_hc[(117,)](
        block,
        residual,
        old_gates,
        norm,
        down,
        gate,
        packed,
        updated,
        normed,
        partials,
        activation,
        gates,
        mixed,
        counters,
        M=rows,
        BM=partials.shape[2],
        SK=partials.shape[1],
        DOWN_DEPTH=3,
        UP_DEPTH=4,
        CTAS=117,
        STATE_STRIDE=48,
        num_warps=8,
        num_stages=4,
        launch_cooperative_grid=True,
        enable_fp_fusion=False,
        maxnreg=160,
    )
    _log_fused_gated_hc_once()
    return updated, normed, mixed, gates

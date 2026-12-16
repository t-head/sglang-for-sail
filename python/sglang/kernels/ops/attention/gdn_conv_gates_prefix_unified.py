# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-2024 SGLang Team

"""GDN prefill. Locate convolution stripes directly in device cu_seqlens."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _gate_values(
    gates, token, valid, SA: gl.constexpr, SB: gl.constexpr, PLA_MODE: gl.constexpr
):
    A, B, head, bias, rate = gates
    a = gl.load(A + token * SA + head[None, :], valid, 0.0).to(gl.float32)
    b = gl.load(B + token * SB + head[None, :], valid, 0.0).to(gl.float32)
    x = a + bias[None, :]
    softplus = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
    beta = 1.0 / (1.0 + gl.exp(-b))
    if not PLA_MODE:
        # FLA rounds through BF16; PLA consumes the FP32 sigmoid directly.
        beta = beta.to(gl.bfloat16).to(gl.float32)
    return rate[None, :] * softplus, beta


@gluon.jit
def _gates_prefix_unified(
    A,
    B,
    Log,
    Bias,
    Cu,
    Chunks,
    Beta,
    G,
    cta,
    TASKS: gl.constexpr,
    HV: gl.constexpr,
    SA: gl.constexpr,
    SB: gl.constexpr,
    SL: gl.constexpr,
    SD: gl.constexpr,
    PLA_MODE: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [1, 4], [0, 1])
    r = gl.arange(0, 32, layout=gl.constexpr(gl.SliceLayout(1, layout)))
    c = gl.arange(0, 4, layout=gl.constexpr(gl.SliceLayout(0, layout)))
    task = cta.to(gl.int64) * 4 + c.to(gl.int64)
    task_valid = task < TASKS
    chunk, head = task // HV, task % HV
    seq = gl.load(Chunks + chunk * 2, task_valid, 0)
    local = gl.load(Chunks + chunk * 2 + 1, task_valid, 0) * 64
    first = gl.load(Cu + seq, task_valid, 0).to(gl.int64)
    end = gl.load(Cu + seq + 1, task_valid, 0).to(gl.int64)
    token0 = first[None, :] + local[None, :] + r.to(gl.int64)[:, None]
    token1 = token0 + 32
    valid0 = task_valid[None, :] & (token0 < end[None, :])
    valid1 = task_valid[None, :] & (token1 < end[None, :])
    bias = gl.load(Bias + head * SD, task_valid, 0.0).to(gl.float32)
    rate = -gl.exp(gl.load(Log + head * SL, task_valid, 0.0).to(gl.float32))
    gates = (A, B, head, bias, rate)
    prefix0, beta0 = _gate_values(gates, token0, valid0, SA, SB, PLA_MODE)
    prefix1, beta1 = _gate_values(gates, token1, valid1, SA, SB, PLA_MODE)
    for stage in gl.static_range(5):
        stride = 1 << stage
        prev = gl.maximum(r - stride, 0)[:, None] + gl.full(
            (32, 4), 0, gl.int32, layout=layout
        )
        prefix0 = gl.where(
            (r >= stride)[:, None], prefix0 + gl.gather(prefix0, prev, axis=0), prefix0
        )
        prefix1 = gl.where(
            (r >= stride)[:, None], prefix1 + gl.gather(prefix1, prev, axis=0), prefix1
        )
    if not PLA_MODE:
        # Scheduling chunks are always 64; only scan64 carries into the second half.
        carry = gl.gather(
            prefix0, gl.full((32, 4), 31, gl.int32, layout=layout), axis=0
        )
        prefix1 = carry + prefix1
    gl.store(Beta + token0 * HV + head[None, :], beta0, valid0)
    gl.store(Beta + token1 * HV + head[None, :], beta1, valid1)
    gl.store(G + token0 * HV + head[None, :], prefix0, valid0)
    gl.store(G + token1 * HV + head[None, :], prefix1, valid1)


@gluon.jit
def _weights(
    Weight, channel, valid, WC: gl.constexpr, WT: gl.constexpr, PACKED: gl.constexpr
):
    # Aligned BF16 conv4 weights fit in a single 64-bit load per channel.
    if PACKED:
        bits = gl.load(Weight.to(gl.pointer_type(gl.uint64)) + channel, valid, 0)
        w0 = bits.to(gl.uint16).to(gl.bfloat16, bitcast=True)
        w1 = (bits >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        w2 = (bits >> 32).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        w3 = (bits >> 48).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    else:
        w0 = gl.load(Weight + channel * WC, valid, 0.0)
        w1 = gl.load(Weight + channel * WC + WT, valid, 0.0)
        w2 = gl.load(Weight + channel * WC + 2 * WT, valid, 0.0)
        w3 = gl.load(Weight + channel * WC + 3 * WT, valid, 0.0)
    return w0, w1, w2, w3


@gluon.jit
def _initial_window(
    buffers,
    first,
    end,
    owner,
    slot,
    history,
    XS: gl.constexpr,
    SS: gl.constexpr,
    SC: gl.constexpr,
    ST: gl.constexpr,
    NUM_SLOTS: gl.constexpr,
    NARROW: gl.constexpr,
    SELECT_SOURCE: gl.constexpr,
):
    X, State, channel, valid = buffers
    index: gl.constexpr = gl.int32 if NARROW else gl.int64
    slot_valid = (slot >= 0) & (slot < NUM_SLOTS)
    state = State + gl.where(slot_valid, slot, 0).to(index) * SS + channel * SC
    keep = valid & slot_valid
    samples = ()
    for j in gl.static_range(3):
        ptr = state + j * ST
        if SELECT_SOURCE:
            # Select the history source per row before issuing the load.
            ptr = gl.where(owner, ptr, X + (first + j - 3) * XS + channel)
            mask = valid & (~owner | history)
        else:
            mask = keep & history
        samples += (gl.load(ptr, mask, 0.0),)
    oldest, middle, last = samples

    # For one or two new tokens the updated tail still contains old samples.
    tails = ()
    for j in gl.static_range(3):
        token = end - 3 + j
        tail = gl.load(X + token * XS + channel, keep & (token >= first), 0.0)
        if j == 0:
            prev = gl.where(end - first == 1, middle, last)
            tail = gl.where(token < first, prev, tail)
        elif j == 1:
            tail = gl.where(token < first, last, tail)
        tails += (tail,)
    for j in gl.static_range(3):
        gl.store(state + j * ST, tails[j], keep)
    return oldest, middle, last


@gluon.jit
def _conv_stripe(
    stripe,
    start,
    stop,
    window,
    XS: gl.constexpr,
    HEADS: gl.constexpr,
    IS_QK: gl.constexpr,
    TILE: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    # BF16 products, FP32 accumulation, then SiLU and optional per-head L2.
    X, dest, feature, channel, valid, weights = stripe
    oldest, middle, last = window
    w0, w1, w2, w3 = weights
    next_x = gl.load(X + start * XS + channel, valid, 0.0)
    for i in gl.static_range(TILE):
        token = start + i
        active = valid & (token < stop)
        x = next_x
        if i < TILE - 1:
            next_x = gl.load(
                X + (token + 1) * XS + channel, valid & (token + 1 < stop), 0.0
            )
        acc = gl.full((TILE, 128), 0.0, gl.float32, layout=LAYOUT)
        acc += (oldest * w0).to(gl.bfloat16).to(gl.float32)
        acc += (middle * w1).to(gl.bfloat16).to(gl.float32)
        acc += (last * w2).to(gl.bfloat16).to(gl.float32)
        acc += (x * w3).to(gl.bfloat16).to(gl.float32)
        y = (acc / (1.0 + gl.exp(-acc))).to(gl.bfloat16)
        if IS_QK:
            yf = y.to(gl.float32)
            norm = gl.sqrt(gl.sum(yf * yf, axis=1) + 1.0e-6)
            # Preserve the original rounding order for each layout.
            if TILE == 8:
                y = (yf / norm[:, None]).to(gl.bfloat16)
            else:
                y = (yf * (1.0 / norm)[:, None]).to(gl.bfloat16)
            gl.store(dest + token * (HEADS * 128), y, active)
        else:
            gl.store(dest + token * (HEADS * 128) + feature, y, active)
        oldest, middle, last = middle, last, x


@gluon.jit
def _preceding(X, start, channel, valid, XS: gl.constexpr):
    return (
        gl.load(X + (start - 3) * XS + channel, valid, 0.0),
        gl.load(X + (start - 2) * XS + channel, valid, 0.0),
        gl.load(X + (start - 1) * XS + channel, valid, 0.0),
    )


@gluon.jit
def _conv_stripes(
    inputs,
    cta,
    TASKS: gl.constexpr,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    IS_QK: gl.constexpr,
    XS: gl.constexpr,
    WC: gl.constexpr,
    WT: gl.constexpr,
    SS: gl.constexpr,
    SC: gl.constexpr,
    ST: gl.constexpr,
    NUM_SLOTS: gl.constexpr,
    PACKED: gl.constexpr,
    NARROW: gl.constexpr,
    TILE: gl.constexpr,
    OWNERS: gl.constexpr,
    STEPS: gl.constexpr,
):
    X, Weight, State, Cu, Slots, Hist, Chunks, Q, K, V = inputs
    heads: gl.constexpr = 2 * HQ if IS_QK else HV
    out_heads: gl.constexpr = HQ if IS_QK else HV
    index: gl.constexpr = gl.int32 if NARROW else gl.int64
    if TILE == 8:
        layout: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    else:
        layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    row = gl.arange(0, TILE, layout=gl.constexpr(gl.SliceLayout(1, layout)))
    col = gl.arange(0, 128, layout=gl.constexpr(gl.SliceLayout(0, layout)))

    if TILE == 8:
        # Each row is an independent (request stripe, head) pair.
        # Reserve whole CTAs for first stripes. Interior stripes use a binary
        # search over request offsets, including repeated offsets for empty requests.
        owners: gl.constexpr = (OWNERS * heads + 7) // 8
        task = cta.to(index) * 8 + row.to(index)
        if cta < owners:
            row_valid = task < OWNERS * heads
            seq, head = task // heads, task % heads
            first = gl.load(Cu + seq, row_valid, 0).to(index)
            end = gl.load(Cu + seq + 1, row_valid, 0).to(index)
            start = first
            row_valid = row_valid & (start < end)
        else:
            offset = task - owners * 8
            head = offset % heads
            boundary = (offset // heads + 1) * 8
            seq = row.to(index) * 0
            for step in gl.static_range(STEPS):
                probe = seq + (1 << (STEPS - 1 - step))
                candidate = gl.load(Cu + probe, probe < OWNERS, 0).to(index)
                seq = gl.where((probe < OWNERS) & (candidate <= boundary), probe, seq)
            first = gl.load(Cu + seq).to(index)
            end = gl.load(Cu + seq + 1).to(index)
            start = boundary + first % 8
            row_valid = (offset < TASKS) & (boundary > first) & (start < end)
            if gl.max(row_valid.to(gl.int32), axis=0) == 0:
                return
    else:
        # Four heads share a chunk and stride through its remaining stripes.
        groups: gl.constexpr = (heads + 3) // 4
        chunk = cta // groups % OWNERS
        part = cta // (groups * OWNERS)
        head = (cta % groups) * 4 + row.to(index)
        seq = gl.load(Chunks + 2 * chunk)
        local = gl.load(Chunks + 2 * chunk + 1).to(gl.int64)
        first = gl.load(Cu + seq).to(index)
        end = gl.load(Cu + seq + 1).to(index)
        base64 = first.to(gl.int64) + local * 64
        if base64 + part * TILE >= end:
            return
        base = base64.to(index)
        stop = gl.minimum(end, base + 64)
        row_valid = head < heads

    feature = head[:, None] * 128 + col.to(index)[None, :]
    channel = feature if IS_QK else 2 * HQ * 128 + feature
    valid = row_valid[:, None] & gl.full((TILE, 128), True, gl.int1, layout=layout)
    weights = _weights(Weight, channel, valid, WC, WT, PACKED)
    if IS_QK:
        dest = gl.where((head < HQ)[:, None], Q + col[None, :], K + col[None, :])
        dest += gl.where(head < HQ, head, head - HQ)[:, None] * 128
    else:
        dest = V

    buffers = (X, State, channel, valid)
    stripe = (X, dest, feature, channel, valid, weights)
    if TILE == 8:
        if cta < owners:
            owner = row_valid & (start == first)
            slot = gl.load(Slots + seq, owner, 0).to(gl.int64)
            slot_valid = owner & (slot >= 0) & (slot < NUM_SLOTS)
            history = gl.load(Hist + seq, slot_valid, 0).to(gl.int1)
            window = _initial_window(
                buffers,
                start[:, None],
                end[:, None],
                owner[:, None],
                slot[:, None],
                history[:, None],
                XS,
                SS,
                SC,
                ST,
                NUM_SLOTS,
                NARROW,
                not PACKED,
            )
        else:
            window = _preceding(X, start[:, None], channel, valid, XS)
        _conv_stripe(
            stripe,
            start[:, None],
            end[:, None],
            window,
            XS,
            out_heads,
            IS_QK,
            TILE,
            layout,
        )
    else:
        begin = base + part * TILE
        while begin < stop:
            if begin == first:
                slot = gl.load(Slots + seq).to(gl.int64)
                history = gl.load(Hist + seq).to(gl.int1)
                window = _initial_window(
                    buffers,
                    first,
                    end,
                    True,
                    slot,
                    history,
                    XS,
                    SS,
                    SC,
                    ST,
                    NUM_SLOTS,
                    NARROW,
                    False,
                )
            else:
                window = _preceding(X, begin, channel, valid, XS)
            _conv_stripe(
                stripe, begin, stop, window, XS, out_heads, IS_QK, TILE, layout
            )
            begin += TASKS * TILE


@gluon.jit
def gdn_conv_gates_prefix_unified_cu_kernel(
    X,
    A,
    B,
    Weight,
    Log,
    Bias,
    State,
    Cu,
    Slots,
    Hist,
    Chunks,
    Q,
    K,
    V,
    Beta,
    G,
    PLA_MODE: gl.constexpr,
    NQK: gl.constexpr,
    NV: gl.constexpr,
    NG: gl.constexpr,
    CQK: gl.constexpr,
    CV: gl.constexpr,
    HQ: gl.constexpr,
    HV: gl.constexpr,
    XS: gl.constexpr,
    SA: gl.constexpr,
    SB: gl.constexpr,
    WC: gl.constexpr,
    WT: gl.constexpr,
    SL: gl.constexpr,
    SD: gl.constexpr,
    SS: gl.constexpr,
    SC: gl.constexpr,
    ST: gl.constexpr,
    NUM_SLOTS: gl.constexpr,
    PACKED: gl.constexpr,
    NARROW: gl.constexpr,
    TILE: gl.constexpr,
    OWNERS: gl.constexpr,
    STEPS: gl.constexpr,
):
    pid = gl.program_id(0)
    inputs = (X, Weight, State, Cu, Slots, Hist, Chunks, Q, K, V)
    # The grid has three contiguous regions: Q/K, V, then gate scans.
    for branch in gl.static_range(2):
        if pid < (CQK if branch == 0 else CQK + CV):
            _conv_stripes(
                inputs,
                pid if branch == 0 else pid - CQK,
                NQK if branch == 0 else NV,
                HQ,
                HV,
                branch == 0,
                XS,
                WC,
                WT,
                SS,
                SC,
                ST,
                NUM_SLOTS,
                PACKED,
                NARROW,
                TILE,
                OWNERS,
                STEPS,
            )
            return
    _gates_prefix_unified(
        A,
        B,
        Log,
        Bias,
        Cu,
        Chunks,
        Beta,
        G,
        pid - CQK - CV,
        NG,
        HV,
        SA,
        SB,
        SL,
        SD,
        PLA_MODE,
    )


def _validate_inputs(
    mixed_qkv,
    a,
    b,
    conv_weight,
    A_log,
    dt_bias,
    *,
    conv_state,
    cu_seqlens,
    cache_indices,
    has_initial_state,
    chunk_indices,
    q_heads,
    k_heads,
    v_heads,
):
    if any(
        type(heads) is not int or heads <= 0 for heads in (q_heads, k_heads, v_heads)
    ):
        raise ValueError("head counts must be positive Python integers")
    if q_heads != k_heads or v_heads % k_heads:
        raise ValueError("Q/K head counts must match and V heads must be a multiple")
    if mixed_qkv.ndim != 2:
        raise ValueError("mixed_qkv must be rank-2 [T,QKV]")
    tokens, channels = mixed_qkv.shape
    if channels != (q_heads + k_heads + v_heads) * 128:
        raise ValueError("mixed_qkv width must match D128 head geometry")
    if conv_weight.shape != (channels, 4):
        raise ValueError("conv_weight must be [channels,4]")
    if conv_state.ndim != 3 or conv_state.shape[1:] != (channels, 3):
        raise ValueError("conv_state must be [slots,channels,3]")
    if a.shape != (tokens, v_heads) or b.shape != a.shape:
        raise ValueError("a and b must be [T,V_heads]")
    if A_log.shape != (v_heads,) or dt_bias.shape != A_log.shape:
        raise ValueError("A_log and dt_bias must be [V_heads]")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be [requests+1]")
    requests = cu_seqlens.numel() - 1
    if cache_indices.shape != (requests,) or has_initial_state.shape != (requests,):
        raise ValueError("slot and history metadata must be [requests]")
    if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
        raise ValueError("chunk_indices must be [chunks,2] with local chunk64 IDs")
    readonly = (
        mixed_qkv,
        a,
        b,
        conv_weight,
        A_log,
        dt_bias,
        cu_seqlens,
        cache_indices,
        has_initial_state,
        chunk_indices,
    )
    if not mixed_qkv.is_cuda or any(
        tensor.device != mixed_qkv.device for tensor in (*readonly, conv_state)
    ):
        raise ValueError("all inputs must be on the same CUDA/PPU device")
    if any(
        tensor.dtype != torch.bfloat16
        for tensor in (mixed_qkv, a, b, conv_weight, conv_state, dt_bias)
    ):
        raise TypeError("projection, convolution and dt_bias tensors must be BF16")
    if A_log.dtype != torch.float32 or has_initial_state.dtype != torch.bool:
        raise TypeError("A_log must be FP32 and history flags must be bool")
    if any(
        tensor.dtype not in (torch.int32, torch.int64)
        for tensor in (cu_seqlens, cache_indices, chunk_indices)
    ):
        raise TypeError("sequence, slot and chunk metadata must be int32 or int64")
    if any(
        not tensor.is_contiguous()
        for tensor in (cu_seqlens, cache_indices, has_initial_state, chunk_indices)
    ):
        raise ValueError("request and chunk metadata must be contiguous")
    if any(
        tensor.stride(1) != 1 or tensor.stride(0) < tensor.shape[1]
        for tensor in (mixed_qkv, a, b)
    ):
        raise ValueError(
            "projection features must be contiguous with nonoverlapping rows"
        )
    if any(
        any(stride <= 0 for stride in tensor.stride())
        for tensor in (*readonly, conv_state)
        if tensor.numel()
    ):
        raise ValueError("nonempty inputs must have positive strides")
    if conv_state.numel():
        span = 1
        for stride, size in sorted(zip(conv_state.stride(), conv_state.shape)):
            if size > 1:
                if stride < span:
                    raise ValueError("conv_state must have nonoverlapping storage")
                span += (size - 1) * stride
    if any(torch._C._is_alias_of(tensor, conv_state) for tensor in readonly):
        raise ValueError("conv_state must not alias inputs or metadata")


def gdn_conv_gates_prefix_unified(
    mixed_qkv,
    a,
    b,
    conv_weight,
    A_log,
    dt_bias,
    *,
    conv_state,
    cu_seqlens,
    cache_indices,
    has_initial_state,
    chunk_indices,
    q_heads: int,
    k_heads: int,
    v_heads: int,
    prefix_chunk_size: int = 64,
):
    """Preprocess BF16 conv4/D128 inputs with no bias and SiLU; return Q/K/V, beta, g.

    chunk_indices always stores (request, local_chunk64), even with scan32.
    The 64 mode matches FLA's natural-log scan64 and BF16-rounded beta; the 32 mode
    produces two independent natural-log scan32 segments and FP32 beta without
    BF16 intermediate rounding for PLA tc01/tc02.
    Q/K use L2 normalization with eps=1e-6. Q/K/V are contiguous BF16; beta/g are
    contiguous FP32. Outputs retain physical T; only tokens covered by cu_seqlens
    are guaranteed to be written.

    Callers ensure CU starts at zero, is monotonic and ends within physical T;
    chunk64 tables are complete and unique, local chunk IDs are nonnegative, and
    active requests use distinct valid cache slots, including slot0.
    Padded chunk rows must lie beyond the end of a valid request. This entry does
    not read device values to validate these semantics.
    Weights and states support positive strides; conv_state must not overlap
    internally. It stores the last three pre-convolution input rows in place.
    Empty requests do not write state; metadata must not alias conv_state.
    """
    if type(prefix_chunk_size) is not int or prefix_chunk_size not in (32, 64):
        raise ValueError("prefix_chunk_size must be the Python integer 32 or 64")
    _validate_inputs(
        mixed_qkv,
        a,
        b,
        conv_weight,
        A_log,
        dt_bias,
        conv_state=conv_state,
        cu_seqlens=cu_seqlens,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        chunk_indices=chunk_indices,
        q_heads=q_heads,
        k_heads=k_heads,
        v_heads=v_heads,
    )
    tokens = mixed_qkv.shape[0]
    chunks = chunk_indices.shape[0]
    requests = cu_seqlens.shape[0] - 1
    num_sms = torch.cuda.get_device_properties(mixed_qkv.device).multi_processor_count
    tile, nqk, nv, cqk, cv = _grid(
        tokens, (requests, chunks), q_heads, k_heads, v_heads, num_sms=num_sms
    )
    q = mixed_qkv.new_empty((1, tokens, q_heads, 128))
    k = mixed_qkv.new_empty((1, tokens, k_heads, 128))
    v = mixed_qkv.new_empty((1, tokens, v_heads, 128))
    beta = torch.empty((1, tokens, v_heads), device=a.device, dtype=torch.float32)
    g_cumsum = torch.empty_like(beta)
    ng = chunks * v_heads

    packed = conv_weight.stride() == (4, 1) and conv_weight.data_ptr() % 8 == 0
    # Guard address arithmetic including masked rows up through the end of
    # the last 64-token tile. Never narrow logical slot IDs before validation.
    limit = (1 << 31) - 1
    narrow = (
        max(
            (tokens + 65) * mixed_qkv.stride(0),
            4 * max(chunks, requests),
            cqk * 8 + 8,
            cv * 8 + 8,
            *(
                sum(n * s for n, s in zip(x.shape, x.stride()))
                for x in (conv_state, conv_weight)
            ),
        )
        <= limit
    )
    total_ctas = cqk + cv + triton.cdiv(ng, 4)
    if chunks:
        with torch.cuda.device(mixed_qkv.device):
            gdn_conv_gates_prefix_unified_cu_kernel[(total_ctas,)](
                mixed_qkv,
                a,
                b,
                conv_weight,
                A_log,
                dt_bias,
                conv_state,
                cu_seqlens,
                cache_indices,
                has_initial_state,
                chunk_indices,
                q,
                k,
                v,
                beta,
                g_cumsum,
                OWNERS=requests if tile == 8 else chunks,
                STEPS=(requests - 1).bit_length() if tile == 8 else 0,
                TILE=tile,
                NARROW=narrow,
                PACKED=packed,
                PLA_MODE=prefix_chunk_size == 32,
                NQK=nqk,
                NV=nv,
                NG=ng,
                CQK=cqk,
                CV=cv,
                HQ=q_heads,
                HV=v_heads,
                XS=mixed_qkv.stride(0),
                SA=a.stride(0),
                SB=b.stride(0),
                WC=conv_weight.stride(0),
                WT=conv_weight.stride(1),
                SL=A_log.stride(0),
                SD=dt_bias.stride(0),
                SS=conv_state.stride(0),
                SC=conv_state.stride(1),
                ST=conv_state.stride(2),
                NUM_SLOTS=conv_state.shape[0],
                num_warps=4,
                enable_fp_fusion=False,
            )
    return q, k, v, beta, g_cumsum


def _grid(tokens, shape, q_heads, k_heads, v_heads, *, num_sms):
    """Bound the number of serial iterations without inspecting device data."""
    requests, chunks = shape
    qk = q_heads + k_heads
    cta_target = num_sms * 8
    # Amortize lookup only on long sequences with enough time parallelism.
    inner = max(0, (tokens - 1) // 8)

    def count(heads):
        return triton.cdiv(requests * heads, 8) + triton.cdiv(inner * heads, 8)

    if (
        chunks > requests
        and tokens >= 32 * requests
        and count(qk) + count(v_heads) > cta_target
    ):
        return 8, inner * qk, inner * v_heads, count(qk), count(v_heads)
    # For short requests, bound each group of four heads to one chunk.
    nq = chunks * triton.cdiv(qk, 4)
    nv = chunks * triton.cdiv(v_heads, 4)
    mean = triton.cdiv(tokens, 4 * max(chunks, 1))
    wave = triton.cdiv(cta_target, max(1, nq + nv))
    # Two or more stripes per chunk on average need all 16 splits.
    # For shorter batches, launch only enough splits to fill a wave.
    splits = 16 if mean >= 2 else min(16, wave)
    return 4, splits, splits, nq * splits, nv * splits

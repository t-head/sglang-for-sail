"""Exact Device Engram WKV row reuse with a compact BF16 miss projection."""

import ctypes as ct
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


ROWS, WIDTH, INNER = 256, 25600, 6144
CAPACITY, WAYS, COMPACT = 512, 4, 32
P = ct.c_void_p
COMPACT_CONFIG = (35, 736, 196608)


class Schedule(ct.Structure):
    _fields_ = [
        ("layout", P),
        ("m", ct.c_uint32),
        ("n", ct.c_uint32),
        ("k", ct.c_uint32),
    ]


class Params(ct.Structure):
    _fields_ = [
        ("a", P),
        ("b", P),
        ("out", P),
        ("m", ct.c_int),
        ("n", ct.c_int),
        ("k", ct.c_int),
        ("lda", ct.c_int),
        ("ldb", ct.c_int),
        ("ldd", ct.c_int),
        ("schedule", Schedule),
    ]


class Kernels:
    def __init__(self, *, cu_count: int):
        binary = Path(__file__).with_name("engram-wkv-row-cache.hgbin")
        if not binary.is_file():
            raise FileNotFoundError(
                f"Build {binary} with scripts/build_dsv41_engram_wkv_row_cache.py"
            )
        self.library = ct.CDLL("libhggc.so")
        load = self.bind("hgModuleLoad", ct.POINTER(P), ct.c_char_p)
        lookup = self.bind("hgModuleGetFunction", ct.POINTER(P), P, ct.c_char_p)
        attribute = self.bind("hgFuncSetAttribute", P, ct.c_int, ct.c_int)
        self.launch = self.bind(
            "hgLaunchKernel", P, *(ct.c_uint,) * 7, P, ct.POINTER(P), P
        )
        self.module = P()
        self.check(load(ct.byref(self.module), os.fsencode(binary)))
        self.dispatch = {}
        # Dense schedules across CUs. The compact grid covers 35 fixed N tiles.
        for name, (grid, threads, shared) in (
            (b"engram_dense_miss", (cu_count, 768, 253952)),
            (b"engram_compact_miss", COMPACT_CONFIG),
        ):
            handle = P()
            self.check(lookup(ct.byref(handle), self.module, name))
            self.check(attribute(handle, 8, shared))
            self.dispatch[name] = (handle, grid, threads, shared)

    def bind(self, name, *args):
        function = getattr(self.library, name)
        function.argtypes = args
        function.restype = ct.c_int
        return function

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"Engram conditional WKV PPU call failed with {code}")

    def project(self, name, activation, weight, output, missing):
        handle, grid, threads, shared = self.dispatch[name]
        rows = activation.shape[0]
        params = Params(
            activation.data_ptr(),
            weight.data_ptr(),
            output.data_ptr(),
            rows,
            WIDTH,
            INNER,
            INNER,
            INNER,
            WIDTH,
            Schedule(None, rows, WIDTH, INNER),
        )
        flag = P(missing.data_ptr())
        args = (P * 2)(ct.addressof(params), ct.addressof(flag))
        stream = torch.cuda.current_stream().cuda_stream
        self.check(
            self.launch(handle, grid, 1, 1, threads, 1, 1, shared, stream, args, None)
        )


@triton.jit
def _lookup(
    keys,
    cache_keys,
    valid,
    buckets,
    hits,
    stride: tl.constexpr,
    cols: tl.constexpr,
    ways: tl.constexpr,
    groups: tl.constexpr,
):
    row = tl.program_id(0)
    ways_index = tl.arange(0, ways)
    bucket_hash = tl.full((), 2166136261, tl.uint32)
    for column in tl.static_range(cols):
        key = tl.load(keys + row * stride + column).to(tl.uint64)
        folded = (key ^ (key >> 32)).to(tl.uint32)
        bucket_hash = (bucket_hash ^ folded) * 16777619
    bucket_hash = bucket_hash ^ (bucket_hash >> 16)
    bucket_hash = bucket_hash * 0x85EBCA6B
    bucket_hash = bucket_hash ^ (bucket_hash >> 13)
    group = (bucket_hash % groups).to(tl.int32)
    slot = group * ways + ways_index
    matches = tl.load(valid + slot) != 0
    for column in tl.static_range(cols):
        expected = tl.load(keys + row * stride + column)
        found = tl.load(cache_keys + slot * cols + column)
        matches = matches & (expected == found)
    hit = tl.min(tl.where(matches, slot, groups * ways), 0)
    tl.store(hits + row, tl.where(hit < groups * ways, hit, -1))
    tl.store(buckets + row, group)


@triton.jit
def _route(hits, by_miss, positions, missing, rows: tl.constexpr, limit: tl.constexpr):
    row = tl.arange(0, rows)
    cold = tl.load(hits + row) < 0
    rank = tl.cumsum(cold.to(tl.int32), 0) - 1
    tl.store(missing, tl.sum(cold.to(tl.int32), 0))
    tl.store(positions + row, tl.where(cold, rank, -1))
    tl.store(by_miss + rank, row, cold & (rank < limit))


@triton.jit
def _pack(
    source,
    target,
    by_miss,
    missing,
    inner: tl.constexpr,
    limit: tl.constexpr,
    tile: tl.constexpr,
):
    count = tl.load(missing)
    if count > 0 and count <= limit:
        compact = tl.program_id(0)
        row = tl.load(by_miss + compact, compact < count, other=0)
        cols = tl.program_id(1) * tile + tl.arange(0, tile)
        val = tl.load(source + row * inner + cols, cols < inner, other=0)
        tl.store(target + compact * inner + cols, val, cols < inner)


@triton.jit
def _publish(
    out,
    compact,
    table,
    hits,
    positions,
    missing,
    width: tl.constexpr,
    limit: tl.constexpr,
    tile: tl.constexpr,
):
    if tl.load(missing) <= limit:
        row = tl.program_id(0)
        col = tl.program_id(1) * tile + tl.arange(0, tile)
        slot = tl.load(hits + row)
        if slot >= 0:
            value = tl.load(table + slot * width + col, col < width, other=0)
        else:
            index = tl.load(positions + row)
            value = tl.load(compact + index * width + col, col < width, other=0)
        tl.store(out + row * width + col, value, col < width)


@triton.jit
def _choose(
    keys,
    cache_keys,
    valid,
    cursor,
    hits,
    buckets,
    selected,
    targets,
    rows: tl.constexpr,
    stride: tl.constexpr,
    cols: tl.constexpr,
    ways: tl.constexpr,
):
    group = tl.program_id(0)
    row = tl.arange(0, rows)
    eligible = (tl.load(buckets + row) == group) & (tl.load(hits + row) < 0)
    first = tl.min(tl.where(eligible, row, rows), 0)
    tl.store(selected + group, first)
    if first < rows:
        way = tl.load(cursor + group)
        slot = group * ways + way
        tl.store(targets + group, slot)
        for column in tl.static_range(cols):
            key = tl.load(keys + first * stride + column)
            tl.store(cache_keys + slot * cols + column, key)
        tl.store(valid + slot, 1)
        tl.store(cursor + group, (way + 1) % ways)


@triton.jit
def _promote(
    out,
    table,
    selected,
    targets,
    width: tl.constexpr,
    rows: tl.constexpr,
    tile: tl.constexpr,
):
    group = tl.program_id(0)
    row = tl.load(selected + group)
    if row < rows:
        slot = tl.load(targets + group)
        col = tl.program_id(1) * tile + tl.arange(0, tile)
        value = tl.load(out + row * width + col, col < width, other=0)
        tl.store(table + slot * width + col, value, col < width)


class EngramWkvRowCache:
    """Per-layer cache, serialized on the first Engram's Verify replay stream."""

    def __init__(self, device, columns, kernels):
        self.kernels = kernels
        self.columns = columns
        self.table = torch.empty((CAPACITY, WIDTH), device=device, dtype=torch.bfloat16)
        self.keys = torch.zeros((CAPACITY, columns), device=device, dtype=torch.int64)
        self.valid = torch.zeros((CAPACITY,), device=device, dtype=torch.int32)
        self.cursor = torch.zeros((CAPACITY // WAYS,), device=device, dtype=torch.int32)

    def reset(self):
        self.valid.zero_()
        self.cursor.zero_()

    def project(self, keys, activation, weight):
        groups = CAPACITY // WAYS
        opts = {"device": activation.device, "dtype": torch.int32}
        hits, buckets, positions = (torch.empty((ROWS,), **opts) for _ in range(3))
        selected, targets = (torch.empty((groups,), **opts) for _ in range(2))
        by_miss = torch.empty((COMPACT,), **opts)
        missing = torch.empty((), **opts)
        inputs = activation.new_empty((COMPACT, INNER))
        compact = activation.new_empty((COMPACT, WIDTH))
        out = activation.new_empty((ROWS, WIDTH))
        _lookup[(ROWS,)](
            keys,
            self.keys,
            self.valid,
            buckets,
            hits,
            keys.stride(0),
            self.columns,
            WAYS,
            groups,
            num_warps=1,
        )
        _route[(1,)](hits, by_miss, positions, missing, ROWS, COMPACT, num_warps=4)
        _pack[(COMPACT, triton.cdiv(INNER, 1024))](
            activation,
            inputs,
            by_miss,
            missing,
            INNER,
            COMPACT,
            1024,
            num_warps=4,
        )
        self.kernels.project(b"engram_compact_miss", inputs, weight, compact, missing)
        self.kernels.project(b"engram_dense_miss", activation, weight, out, missing)
        _publish[(ROWS, triton.cdiv(WIDTH, 2048))](
            out,
            compact,
            self.table,
            hits,
            positions,
            missing,
            WIDTH,
            COMPACT,
            2048,
            num_warps=4,
        )
        _choose[(groups,)](
            keys,
            self.keys,
            self.valid,
            self.cursor,
            hits,
            buckets,
            selected,
            targets,
            ROWS,
            keys.stride(0),
            self.columns,
            WAYS,
            num_warps=4,
        )
        _promote[(groups, triton.cdiv(WIDTH, 2048))](
            out,
            self.table,
            selected,
            targets,
            WIDTH,
            ROWS,
            2048,
            num_warps=4,
        )
        return out, missing

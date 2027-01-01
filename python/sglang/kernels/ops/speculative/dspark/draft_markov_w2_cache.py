"""Keep exact BF16 Draft W2 rows across serialized full-B64 replays."""

import ctypes as ct
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


ROWS, VOCAB, HIDDEN, CAPACITY = 64, 129280, 256, 128
THREADS, SMEM = 928, 253952
P = ct.c_void_p


class Scheduler(ct.Structure):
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
        ("scheduler", Scheduler),
    ]


@triton.jit
def _resolve(
    tokens,
    token_slots,
    cache_keys,
    cursor,
    safe_tokens,
    slots,
    miss,
    C: tl.constexpr,
    V: tl.constexpr,
):
    row = tl.arange(0, 64)
    token = tl.load(tokens + row)
    valid = (token >= 0) & (token < V)
    # Check before narrowing; large int64 IDs must not alias valid IDs.
    index = tl.where(valid, token, 0).to(tl.int32)
    tl.store(safe_tokens + row, index)
    old_slot = tl.load(token_slots + index, valid, other=-1)
    old_key = tl.load(cache_keys + old_slot, (old_slot >= 0) & (old_slot < C), other=-1)
    is_miss = ~valid | (old_key != index)
    count = tl.sum(is_miss.to(tl.int32), 0)
    tl.store(miss, count)
    if count == 0:
        tl.store(slots + row, old_slot)
    else:
        # Only the earliest row for each missing token claims storage.
        same = token[:, None] == token[None, :]
        first = tl.min(tl.where(same, row[None, :], 64), 1)
        insert = valid & is_miss & (row == first)
        order = tl.cumsum(insert.to(tl.int32), 0)
        start = tl.load(cursor)
        slot = (start + order - 1) % C
        # -1: use the uncached projection. -2: invalid token, return neutral bias.
        tl.store(slots + row, tl.where(valid, tl.where(insert, slot, -1), -2))
        tl.store(cache_keys + slot, index, insert)
        tl.store(token_slots + index, slot, insert)
        tl.store(cursor, (start + tl.sum(insert.to(tl.int32), 0)) % C)


@triton.jit
def _serve_or_promote(rows, cache, slots, miss, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    if slot == -2 or slot >= 0:
        j = tl.program_id(1) * TILE + tl.arange(0, TILE)
        if slot == -2:
            tl.store(rows + row * N + j, 0, j < N)
        elif tl.load(miss) > 0:
            values = tl.load(rows + row * N + j, j < N, other=0)
            tl.store(cache + slot * N + j, values, j < N)
        else:
            values = tl.load(cache + slot * N + j, j < N, other=0)
            tl.store(rows + row * N + j, values, j < N)


class W2Kernel:
    def __init__(self):
        path = Path(__file__).with_name("markov-cache-w2.hgbin")
        if not path.is_file():
            raise FileNotFoundError(
                "Build the PPU Draft Markov artifact with scripts/build_ppu_markov_cache_w2.py"
            )
        self.library = ct.CDLL("libhggc.so")
        load = self.bind("hgModuleLoad", ct.POINTER(P), ct.c_char_p)
        function = self.bind("hgModuleGetFunction", ct.POINTER(P), P, ct.c_char_p)
        attr = self.bind("hgFuncSetAttribute", P, ct.c_int, ct.c_int)
        self.launch = self.bind(
            "hgLaunchKernel", P, *(ct.c_uint,) * 7, P, ct.POINTER(P), P
        )
        self.module = P()
        self.handle = P()
        self.check(load(ct.byref(self.module), os.fsencode(path)))
        self.check(function(ct.byref(self.handle), self.module, b"markov_cache_w2"))
        self.check(attr(self.handle, 8, SMEM))

    def bind(self, name, *arguments):
        fn = getattr(self.library, name)
        fn.argtypes = arguments
        fn.restype = ct.c_int
        return fn

    @staticmethod
    def check(code):
        if code != 0:
            raise RuntimeError(f"Draft Markov W2 PPU call returned {code}")

    def project(self, activation, weight, output, miss):
        params = Params(
            activation.data_ptr(),
            weight.data_ptr(),
            output.data_ptr(),
            ROWS,
            VOCAB,
            HIDDEN,
            HIDDEN,
            HIDDEN,
            VOCAB,
            Scheduler(None, ROWS, VOCAB, HIDDEN),
        )
        flag = P(miss.data_ptr())
        argv = (P * 2)(ct.addressof(params), ct.addressof(flag))
        stream = torch.cuda.current_stream().cuda_stream
        self.check(
            self.launch(self.handle, 36, 1, 1, THREADS, 1, 1, SMEM, stream, argv, None)
        )


class MarkovW2Cache:
    """A stage-2/3 cache owned by one Draft sampler on its replay stream."""

    def __init__(self, device, kernel):
        self.kernel = kernel
        self.rows = torch.empty((CAPACITY, VOCAB), dtype=torch.bfloat16, device=device)
        self.keys = torch.full((CAPACITY,), -1, dtype=torch.int32, device=device)
        self.mapping = torch.full((VOCAB,), -1, dtype=torch.int32, device=device)
        self.cursor = torch.zeros((), dtype=torch.int32, device=device)

    def reset(self):
        self.keys.fill_(-1)
        self.mapping.fill_(-1)
        self.cursor.zero_()

    def _prepare_rows(self, tokens, embed, weight):
        output = torch.empty((ROWS, VOCAB), dtype=torch.bfloat16, device=weight.device)
        safe_tokens = torch.empty((ROWS,), dtype=torch.int64, device=weight.device)
        slots = torch.empty((ROWS,), dtype=torch.int32, device=weight.device)
        missing = torch.empty((), dtype=torch.int32, device=weight.device)
        _resolve[(1,)](
            tokens,
            self.mapping,
            self.keys,
            self.cursor,
            safe_tokens,
            slots,
            missing,
            CAPACITY,
            VOCAB,
            num_warps=4,
        )
        activation = embed(safe_tokens).to(weight.dtype).contiguous()
        self.kernel.project(activation, weight, output, missing)
        return output, slots, missing

    def project(self, tokens, embed, weight):
        output, slots, missing = self._prepare_rows(tokens, embed, weight)
        _serve_or_promote[(ROWS, triton.cdiv(VOCAB, 2048))](
            output,
            self.rows,
            slots,
            missing,
            VOCAB,
            2048,
            num_warps=4,
        )
        return output, missing

"""PPU Verify top-1 kernel launch and final reduction."""

import ctypes as ct
import os

import torch
import triton
import triton.language as tl


M, N, K = 256, 129280, 5120
WARP_N = 80
PARTS = N // WARP_N
SHARED_BYTES = 221184
MAX_DYNAMIC_SHARED_ATTRIBUTE = 8  # HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES

@triton.jit
def finalize_dynamic_greedy(partials, omit, native, eager_torch, count: tl.constexpr, tile: tl.constexpr):
    if tl.load(omit) != 0:
        row = tl.program_id(0)
        part = tl.arange(0, tile)
        valid = part < count
        keys = tl.load(partials + row * count + part, valid, other=0).to(tl.uint64)
        score = (keys >> 32).to(tl.uint32)
        best = tl.max(score, 0)
        payload = keys.to(tl.uint32)
        token = part * 80 + (payload & 255).to(tl.int32)
        best_token = tl.min(tl.where(valid & (score == best), token, 2147483647), 0)
        nan = ((payload >> 8) & 255).to(tl.int32)
        first_nan = tl.min(tl.where(valid & (nan < 80), part * 80 + nan, 2147483647), 0)
        tl.store(native + row, best_token)
        tl.store(eager_torch + row, tl.where(first_nan == 2147483647, best_token, first_nan))


class Scheduler(ct.Structure):
    _fields_ = [("layout", ct.c_void_p), ("m", ct.c_uint32),
                ("n", ct.c_uint32), ("k", ct.c_uint32)]


class Params(ct.Structure):
    _fields_ = [("a", ct.c_void_p), ("b", ct.c_void_p), ("out", ct.c_void_p),
                ("m", ct.c_int), ("n", ct.c_int), ("k", ct.c_int),
                ("lda", ct.c_int), ("ldb", ct.c_int), ("ldd", ct.c_int),
                ("scheduler", Scheduler)]


class Driver:
    def __init__(self, binary):
        self.library = ct.CDLL("libhggc.so")
        self.load = self.bind("hgModuleLoad", ct.POINTER(ct.c_void_p), ct.c_char_p)
        self.get_function = self.bind(
            "hgModuleGetFunction", ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p
        )
        self.set_attr = self.bind("hgFuncSetAttribute", ct.c_void_p, ct.c_int, ct.c_int)
        self.launch = self.bind("hgLaunchKernel", ct.c_void_p, *(ct.c_uint,) * 7,
                                ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p)
        self.module = ct.c_void_p()
        self.check(self.load(ct.byref(self.module), os.fsencode(binary)), "module load")

    def bind(self, name, *args):
        fn = getattr(self.library, name)
        fn.argtypes = args
        fn.restype = ct.c_int
        return fn

    @staticmethod
    def check(code, operation):
        if code != 0:
            raise RuntimeError(f"{operation} failed with PPU driver code {code}")

    def kernel(self, name):
        fn = ct.c_void_p()
        self.check(self.get_function(ct.byref(fn), self.module, name.encode()), name)
        self.check(self.set_attr(fn, MAX_DYNAMIC_SHARED_ATTRIBUTE, SHARED_BYTES), "shared memory attribute")
        return fn

    def run(self, fn, a, b, output):
        params = Params(a.data_ptr(), b.data_ptr(), output.data_ptr(), M, N, K, K, K, N,
                        Scheduler(None, M, N, K))
        pointers = (ct.c_void_p * 1)(ct.addressof(params))
        stream = torch.cuda.current_stream().cuda_stream
        self.check(self.launch(fn, 36, 1, 1, 512, 1, 1, SHARED_BYTES, stream, pointers, None),
                   "FP32 Verify Head launch")

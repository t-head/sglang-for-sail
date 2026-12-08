# SPDX-License-Identifier: Apache-2.0
"""Compile the two V900P H8 attention schedules selected by union metadata."""

import cutlass
from cutlass import Float32, Int32, cute

from .compile_cache import cached_compile_function


@cached_compile_function
def compile_adaptive_attention(
    union_capacity: int,
    device_key: tuple[str, int, tuple[int, int]],
    logical_q_heads: int,
    split_group: bool,
):
    device_type, _, capability = device_key
    if device_type != "cuda" or capability[0] != 9 or logical_q_heads != 8:
        raise ValueError("V900P adaptive prefill requires CUDA capability 9.x and H8")
    from .sm90.prefill_union_paged_ppu_adaptive import (
        PpuPrefillFullGroup,
        PpuPrefillSplitGroup,
    )

    kernel_type = PpuPrefillSplitGroup if split_group else PpuPrefillFullGroup
    threads = 384 if split_group else 512
    group = 8 if split_group else 16

    kernel = kernel_type(
        dtype=cutlass.BFloat16,
        logical_q_heads=logical_q_heads,
        head_dim=192,
        head_dim_v=192,
        block_n=64,
        num_threads=threads,
        q_group=group,
        max_union_windows=union_capacity,
        per_query_positions=True,
        ppu_prefill=True,
    )

    def fake(dtype, shape, stride, alignment):
        return cute.runtime.make_fake_tensor(
            dtype, shape, stride, assumed_align=alignment
        )

    def union():
        return fake(Int32, (cute.sym_int(), union_capacity), (union_capacity, 1), 4)

    def vector():
        return fake(Int32, (cute.sym_int(),), (1,), 4)

    def rows():
        return fake(
            cutlass.BFloat16,
            (cute.sym_int(), logical_q_heads, 192),
            (logical_q_heads * 192, 192, 1),
            16,
        )

    kv = (cute.sym_int(), 16, 1, 192), (3072, 192, 192, 1)
    extras = (vector(),)
    if split_group:
        extras += (fake(Int32, (cute.sym_int(), 2), (2, 1), 4),)
        extras += tuple(
            fake(Int32, (cute.sym_int(), 2, 4104), (8208, 4104, 1), 4) for _ in range(3)
        )
    return cute.compile(
        kernel,
        rows(),
        fake(cutlass.BFloat16, *kv, 16),
        fake(cutlass.BFloat16, *kv, 16),
        union(),
        union(),
        vector(),
        union(),
        vector(),
        vector(),
        vector(),
        None,
        rows(),
        fake(Float32, (cute.sym_int(), logical_q_heads), (logical_q_heads, 1), 4),
        *extras,
        Float32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 2",
    )

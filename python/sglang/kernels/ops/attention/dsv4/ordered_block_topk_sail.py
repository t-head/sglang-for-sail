"""Select the long-context publisher's earlier blocks in ascending logical order."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

from .utils import make_name


@cache_once
def _ordered_block_module():
    return load_jit(
        make_name("ordered_block_topk_sail"),
        cuda_files=["deepseek_v4/ordered_block_topk_sail.cuh"],
        cuda_wrappers=[("select", "OrderedBlockTopK::run")],
    )


@triton.jit
def _predict_block_window(maxima, counts, low, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(counts + row)
    if count > 2047:
        i = tl.arange(0, 256)
        group = i // 4
        pos = group * count // 64 + (group * 73 + 19) % (count // 64 - 3) + i % 4
        x = tl.load(maxima + row * STRIDE + pos).to(tl.float32)
        ranked = tl.topk(x, 64)
        rank = tl.minimum(63, tl.maximum(0, 2047 * 256 // count - 1))
        guess = tl.sum(tl.where(tl.arange(0, 64) == rank, ranked, 0.0), 0)
        bits = guess.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
        bits = tl.where(bits == 0x8000, 0, bits)
        key = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
        window = tl.maximum(0, key - 8)
    else:
        window = 0
    tl.store(low + row, window)


def select_ordered_blocks(maxima, counts):
    rows, width = maxima.shape
    assert 0 < width <= 18432
    low = torch.empty_like(counts)
    selected = counts.new_empty((rows, 2048))
    _predict_block_window[(rows,)](maxima, counts, low, maxima.stride(0), num_warps=4)
    _ordered_block_module().select(maxima, counts, low, selected[:, :2047])
    return selected

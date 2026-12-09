"""Pack PPU MegaAttention output for the eight-group WO_A decode GEMM."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_wo_a_kernel(
    X, SF, Y, Packed, Counts, rows, sf_row, sf_group, sf_word, BLOCK: tl.constexpr
):
    # One CTA per 4096-byte activation row. Separate CTAs write complete
    # scale tiles, including neutral UE8M0 padding for the last tile.
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    if pid < rows * 8:
        data_group = pid % 8
        data_row = pid // 8
        data = tl.load(X + pid * BLOCK + offsets)
        tl.store(Y + (data_group * rows + data_row) * BLOCK + offsets, data)
        if pid < 8:
            tl.store(Counts + pid, rows)
    else:
        index = (pid - rows * 8) * BLOCK + offsets
        tile = index // (32 * 128)
        group = tile // tl.cdiv(rows, 128)
        row = (tile % tl.cdiv(rows, 128)) * 128 + (index // 4 % 32) + (index % 4) * 32
        word = index // 128 % 32
        offset = row * sf_row + group * sf_group + word * sf_word
        scale = tl.load(SF + offset, row < rows, 0x7F7F7F7F)
        tl.store(Packed + index, scale)


def pack_wo_a_decode(data: torch.Tensor, scales: torch.Tensor):
    rows = data.shape[0]
    assert data.shape == (rows, 8, 4096) and data.dtype == torch.float8_e4m3fn
    assert scales.shape == (rows, 8, 32) and scales.dtype == torch.int32
    assert data.is_contiguous()
    assert data.device == scales.device and 0 < rows <= 192
    tiles = triton.cdiv(rows, 128)
    x = data.new_empty((8, rows, 4096))
    sf = scales.new_empty((8, tiles * 128, 32))
    counts = scales.new_empty((8,))
    _pack_wo_a_kernel[(rows * 8 + 64 * tiles,)](
        data.view(torch.int64),
        scales,
        x.view(torch.int64),
        sf,
        counts,
        rows,
        *scales.stride(),
        512,
    )
    return x, sf, counts

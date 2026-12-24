"""Fused NeoX RoPE, Hadamard and FP4 packing for the PPU indexer."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import is_sail


@cache_once
def _kernel():
    return load_jit(
        "ppu_fp4_indexer_q",
        "fixed",
        cuda_files=["dsa/ppu_fp4_indexer/q_rope_hadamard.cuh"],
        cuda_wrappers=[("run", "KgQRopeHadMxfp4::run")],
        extra_cuda_cflags=[
            "-DKG_ROPE_VARIANT=0",
            "-DKG_QSIGN=1",
            "-DKG_QBF2=1",
            "-DKG_QE4=1",
        ],
    ).run


def pack_q(query, positions, cos_sin_cache):
    if not is_sail() or torch.cuda.get_device_capability(query.device) != (8, 9):
        raise RuntimeError("Fused NeoX FP4 indexer queries require an M890 PPU")
    tokens, heads, _ = query.shape
    flat = query.reshape(-1, 128)
    if flat.stride(1) != 1 or flat.stride(0) % 8 or flat.data_ptr() % 16:
        # A contiguous view may still have a misaligned storage offset.
        flat = flat.clone(memory_format=torch.contiguous_format)
    packed = torch.empty((tokens, heads, 64), dtype=torch.uint8, device=query.device)
    scales = torch.empty((tokens, heads), dtype=torch.int32, device=query.device)
    _kernel()(
        flat,
        positions.contiguous(),
        cos_sin_cache,
        packed.view(-1, 64),
        scales.view(-1),
        heads,
        128**-0.5,
    )
    return packed, scales

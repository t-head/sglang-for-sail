# SPDX-License-Identifier: Apache-2.0
"""Step5 TC01 attention on ZW810E, with SGLang's packed selection and split KV."""

import functools
import logging

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.step5 import is_ppu_device


@cache_once
def _jit_attention_810e():
    return load_jit(
        "step5_attention_810e",
        cuda_files=["step5_dsa/sparse_attention_810e.cuh"],
        cuda_wrappers=[("run", "sglang::step5_810e::run")],
        extra_cuda_cflags=["-mllvm", "-ppu-sink-aggre=true"],
    )


@functools.cache
def is_810e(device):
    return (
        is_ppu_device(device)
        and torch.cuda.get_device_capability(device) == (8, 0)
        and "810E" in torch.cuda.get_device_name(device)
    )


def allocate_splits(rows, heads, device, *, prefill=False):
    """Allocate graph-stable fragment and (max, denominator) buffers."""
    if not _available():
        return None, None
    # Keep up to 192 independent warps in flight, bounding graph scratch.
    splits = next(s for s in (32, 16, 8, 4, 2, 1) if rows * s <= 192 or s == 1)
    if prefill and rows > 32:
        splits = 1
    shape = (rows if splits > 1 else 0, splits, heads)
    return (
        torch.empty((*shape, 192), dtype=torch.float32, device=device),
        torch.empty((*shape, 2), dtype=torch.float32, device=device),
    )


@functools.cache
def _available():
    try:
        _jit_attention_810e()
    except Exception:
        logging.getLogger(__name__).warning(
            "Step5 TC01 JIT build failed, using portable attention", exc_info=True
        )
        return False
    return True


def can_run(q, k, v, packed, out, lse):
    return (
        is_810e(q.device)
        and q.ndim == 3
        and q.shape[0] > 0
        and q.shape[1] in (4, 8, 16)
        and q.shape[2] == 192
        and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        and k.shape == v.shape
        and k.shape[1:] == (1, 192)
        and k.shape[0] > 0
        and k.shape[0] % 8 == 0
        and packed.dtype == torch.int64
        and packed.ndim == 2
        and packed.shape[0] == q.shape[0]
        and 0 < packed.shape[1] <= 513
        and out.shape == q.shape
        and lse is not None
        and lse.shape == q.shape[:2]
        and lse.dtype == torch.float32
        and all(t.data_ptr() % 16 == 0 for t in (q, k, v, out))
        and all(t.is_contiguous() for t in (q, k, v, packed, out, lse))
    )


def run_attention(
    q,
    k,
    v,
    packed,
    counts,
    lengths,
    valid_rows,
    partial,
    stats,
    out,
    lse,
    scale,
    gate=None,
    *,
    prefill=False,
):
    _jit_attention_810e().run(
        q,
        k,
        v,
        packed,
        counts,
        lengths,
        valid_rows,
        partial,
        stats,
        out,
        lse,
        gate if gate is not None else q,
        gate is not None,
        float(scale),
        prefill,
    )

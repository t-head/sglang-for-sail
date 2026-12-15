# SPDX-License-Identifier: Apache-2.0
"""Host adapter for the V900P Step5 sparse prefill kernels.

The framework owns the union/attention workspace; this entry validates the
launch contract and dispatches the compiled CuTe stages. It retains no tensors
and allocates no CUDA storage.
"""

import math

import torch

from .cute_utils import device_cache_key
from .prefill_dispatch import compile_prefill_sm90
from .prefill_union import _compile_union


def _check(name, tensor, shape, dtype, device, alignment):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device != device
        or tensor.dtype != dtype
        or tuple(tensor.shape) != shape
        or not tensor.is_contiguous()
        or tensor.data_ptr() % alignment
    ):
        raise ValueError(f"V900P prefill invalid {name}")


def launch_v900p_prefill(
    q,
    k,
    v,
    *,
    packed,
    counts,
    query_positions,
    group_query_start,
    group_query_end,
    num_region_bins,
    workspace,
    out,
    lse,
    scale,
):
    """Run union then attention with caller-owned framework workspace."""
    if (
        not workspace.ppu_cute_enabled
        or q.device.type != "cuda"
        or torch.version.hip is not None
        or torch.cuda.get_device_name(q.device) != "ZW-V900P"
        or torch.cuda.get_device_capability(q.device)[0] != 9
    ):
        raise ValueError("V900P CuTe prefill workspace/device is not enabled")
    if q.ndim != 3 or q.shape[1] not in (8, 16) or q.shape[2] != 192:
        raise ValueError("V900P prefill requires [Q,H8/H16,192]")
    if k.ndim != 3 or tuple(k.shape[1:]) != (1, 192) or k.shape[0] % 64:
        raise ValueError("Expected page64-aligned [slots,1,192] K/V")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid attention scale")
    if not 1 <= num_region_bins <= 131072 or num_region_bins & (num_region_bins - 1):
        raise ValueError("Invalid logical region-bin capacity")
    rows, heads, _ = q.shape
    groups = group_query_start.numel()
    if workspace.union_physical.ndim != 2:
        raise ValueError("Union workspace requires [G,C]")
    capacity = workspace.union_physical.shape[1]
    if not min(16 * 513, num_region_bins) <= capacity <= 16 * 513:
        raise ValueError("Union workspace could truncate selected regions")
    for name, tensor, shape, dtype, alignment in (
        ("Q", q, (rows, heads, 192), torch.bfloat16, 16),
        ("K", k, tuple(k.shape), torch.bfloat16, 16),
        ("V", v, tuple(k.shape), torch.bfloat16, 16),
        ("packed", packed, (rows, 513), torch.int64, 8),
        ("counts", counts, (rows,), torch.int32, 4),
        ("query_positions", query_positions, (rows,), torch.int32, 4),
        ("group_start", group_query_start, (groups,), torch.int32, 4),
        ("group_end", group_query_end, (groups,), torch.int32, 4),
        (
            "union_physical",
            workspace.union_physical,
            (groups, capacity),
            torch.int32,
            4,
        ),
        ("union_logical", workspace.union_logical, (groups, capacity), torch.int32, 4),
        ("union_counts", workspace.union_counts, (groups,), torch.int32, 4),
        ("membership", workspace.membership, (groups, capacity), torch.int32, 4),
        (
            "bitset",
            workspace.bitset,
            (groups, (num_region_bins + 31) // 32),
            torch.int32,
            4,
        ),
        ("out", out, (rows, heads, 192), torch.bfloat16, 16),
        ("lse", lse, (rows, heads), torch.float32, 4),
    ):
        _check(name, tensor, shape, dtype, q.device, alignment)
    if workspace.ppu_adaptive:
        if heads != 8:
            raise ValueError("Adaptive workspace requires H8")
        for name, shape, dtype in (
            ("ppu_routes", (groups,), torch.int32),
            ("ppu_small_counts", (groups, 2), torch.int32),
            ("ppu_small_physical", (groups, 2, 4104), torch.int32),
            ("ppu_small_logical", (groups, 2, 4104), torch.int32),
            ("ppu_small_members", (groups, 2, 4104), torch.int32),
            ("ppu_route_counter", (1,), torch.int64),
            ("ppu_batch_route", (1,), torch.int32),
        ):
            _check(
                name,
                getattr(workspace, name),
                shape,
                dtype,
                q.device,
                8 if dtype == torch.int64 else 4,
            )
    if not rows or not groups:
        return

    key = device_cache_key(q.device)
    words = packed.view(torch.int32)
    union_args = (
        words[:, 0::2],
        words[:, 1::2],
        counts,
        group_query_start,
        group_query_end,
        workspace.bitset,
        workspace.union_physical,
        workspace.union_logical,
        workspace.union_counts,
        workspace.membership,
        groups,
        rows,
    )
    attention_args = (
        q,
        k.view(-1, 16, 1, 192),
        v.view(-1, 16, 1, 192),
        workspace.union_physical,
        workspace.union_logical,
        workspace.union_counts,
        workspace.membership,
        query_positions,
        group_query_start,
        group_query_end,
        None,
        out,
        lse,
        float(scale),
    )
    if not workspace.ppu_adaptive:
        _compile_union(num_region_bins, capacity, key, 2)(*union_args)
        compile_prefill_sm90(capacity, key, heads)(*attention_args)
        return

    from .prefill_adaptive_dispatch import compile_adaptive_attention
    from .prefill_union_adaptive import compile_adaptive_union

    extra = (
        workspace.ppu_batch_route,
        workspace.ppu_small_counts,
        workspace.ppu_small_physical,
        workspace.ppu_small_logical,
        workspace.ppu_small_members,
    )
    adaptive_union_args = (
        *union_args[:3],
        query_positions,
        *union_args[3:-2],
        workspace.ppu_routes,
        *extra[1:],
        workspace.ppu_route_counter,
        workspace.ppu_batch_route,
        *union_args[-2:],
    )
    compile_adaptive_union(num_region_bins, capacity, 2, key, packed_input=True)(
        *adaptive_union_args
    )
    compile_adaptive_attention(capacity, key, 8, split_group=False)(
        *attention_args[:-1], workspace.ppu_batch_route, attention_args[-1]
    )
    compile_adaptive_attention(capacity, key, 8, split_group=True)(
        *attention_args[:-1], *extra, attention_args[-1]
    )

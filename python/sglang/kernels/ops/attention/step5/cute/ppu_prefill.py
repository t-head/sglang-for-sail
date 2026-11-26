# Copyright (c) 2026 StepFun Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V900P BF16 D192 sparse prefill for one KV head and H8/H16 query heads.

Create one plan per concurrently executing stream. Allocation and compilation
happen before capture; bound union/attention calls only use caller-owned buffers.
Tensor layouts, selection packing and Graph capture are documented on the plan
API below.
"""

from dataclasses import dataclass

import torch

from .prefill_dispatch import compile_prefill_sm90
from .prefill_union import _compile_union


@dataclass
class PpuPrefillPlan:
    logical_q_heads: int
    total_q: int
    buffers: dict
    adaptive: bool = False

    @classmethod
    def create(cls, query_lengths, max_kv_tokens, logical_q_heads, device):
        """Allocate workspaces; query groups never cross request boundaries."""
        lengths = tuple(int(n) for n in query_lengths)
        heads = int(logical_q_heads)
        max_kv = int(max_kv_tokens)
        device = torch.device(device)
        if device.type != "cuda" or heads not in (8, 16):
            raise ValueError("PPU prefill requires CUDA H8/H16")
        if any(n < 0 for n in lengths) or not 1 <= max_kv <= 1048576:
            raise ValueError("Invalid query lengths or KV capacity")
        adaptive = heads == 8 and max_kv >= 65536 and sum(lengths) >= 8192
        q_group = 8 if heads == 16 else 16
        starts, ends, offset = [], [], 0
        for length in lengths:
            starts.extend(range(offset, offset + length, q_group))
            ends.extend(
                min(start + q_group, offset + length)
                for start in range(offset, offset + length, q_group)
            )
            offset += length
        if offset >= 2**31:
            raise ValueError("Query rows must fit int32 addressing")
        bins = 1 << (max(1, (max_kv + 7) // 8) - 1).bit_length()
        capacity = min(16 * 513, bins)
        groups = len(starts)

        def empty(*shape):
            return torch.empty(shape, dtype=torch.int32, device=device)

        buffers = dict(
            group_query_start=torch.tensor(starts, dtype=torch.int32, device=device),
            group_query_end=torch.tensor(ends, dtype=torch.int32, device=device),
            num_region_bins=bins,
            union_physical=empty(groups, capacity),
            union_logical=empty(groups, capacity),
            union_counts=empty(groups),
            membership=empty(groups, capacity),
            bitset=empty(groups, (bins + 31) // 32),
        )
        if adaptive:
            buffers.update(
                routes=empty(groups),
                small_counts=empty(groups, 2),
                small_physical=empty(groups, 2, 4104),
                small_logical=empty(groups, 2, 4104),
                small_members=empty(groups, 2, 4104),
            )
            buffers.update(
                route_counter=torch.zeros(1, dtype=torch.int64, device=device),
                batch_route=empty(1),
            )
        return cls(heads, offset, buffers, adaptive)

    def bind(self, q, k, v, *, packed, counts, query_positions, out, lse, scale):
        """Compile and bind inputs; return allocation-free stage callables."""
        if torch.cuda.get_device_name(q.device) != "ZW-V900P":
            raise ValueError("This explicit prefill plan requires ZW-V900P")
        shape = (self.total_q, self.logical_q_heads, 192)
        if tuple(q.shape) != shape or tuple(out.shape) != shape:
            raise ValueError("Q/out do not match the plan")
        if (
            tuple(lse.shape) != shape[:2]
            or lse.dtype != torch.float32
            or lse.device != q.device
            or not lse.is_contiguous()
        ):
            raise ValueError("LSE must be FP32 [Q,H]")
        for tensor in (q, k, v, out):
            if (
                tensor.device != q.device
                or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
            ):
                raise ValueError("Q/K/V/out must be contiguous BF16 on one device")
            if tensor.data_ptr() % 16:
                raise ValueError("Q/K/V/out must be 16-byte aligned")
        if (
            k.ndim != 3
            or tuple(k.shape[1:]) != (1, 192)
            or v.shape != k.shape
            or len(k) % 16
        ):
            raise ValueError(
                "Expected native contiguous KV [slots,1,192], slots divisible by 16"
            )
        for tensor, dtype, expected in (
            (packed, torch.int64, (self.total_q, 513)),
            (counts, torch.int32, (self.total_q,)),
            (query_positions, torch.int32, (self.total_q,)),
        ):
            if (
                tensor.device != q.device
                or tensor.dtype != dtype
                or tuple(tensor.shape) != expected
                or not tensor.is_contiguous()
            ):
                raise ValueError("Invalid selection/position buffers")
        if not self.total_q:
            return dict(total=lambda: None, union=lambda: None, attention=lambda: None)
        b = self.buffers
        for name, tensor in b.items():
            if isinstance(tensor, torch.Tensor) and (
                tensor.device != q.device
                or tensor.dtype
                != (torch.int64 if name == "route_counter" else torch.int32)
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    "Plan buffers must have the declared dtype and Q device"
                )
        index = (
            q.device.index
            if q.device.index is not None
            else torch.cuda.current_device()
        )
        key = ("cuda", index, torch.cuda.get_device_capability(q.device))
        capacity = b["union_physical"].shape[1]
        words = packed.view(torch.int32)
        groups = len(b["union_counts"])
        union_args = (
            words[:, 0::2],
            words[:, 1::2],
            counts,
            b["group_query_start"],
            b["group_query_end"],
            b["bitset"],
            b["union_physical"],
            b["union_logical"],
            b["union_counts"],
            b["membership"],
            groups,
            self.total_q,
        )
        attention_args = (
            q,
            k.view(-1, 16, 1, 192),
            v.view(-1, 16, 1, 192),
            b["union_physical"],
            b["union_logical"],
            b["union_counts"],
            b["membership"],
            query_positions,
            b["group_query_start"],
            b["group_query_end"],
            None,
            out,
            lse,
            float(scale),
        )

        if self.adaptive:
            from .prefill_adaptive_dispatch import compile_adaptive_attention
            from .prefill_union_adaptive import compile_adaptive_union

            union = compile_adaptive_union(
                b["num_region_bins"], capacity, 2, key, packed_input=True
            )
            full_group = compile_adaptive_attention(capacity, key, 8, split_group=False)
            split_group = compile_adaptive_attention(capacity, key, 8, split_group=True)
            extra = (
                b["batch_route"],
                b["small_counts"],
                b["small_physical"],
                b["small_logical"],
                b["small_members"],
            )
            union_args = (
                *union_args[:-2],
                b["routes"],
                *extra[1:],
                b["route_counter"],
                b["batch_route"],
                *union_args[-2:],
            )
            union_args = (*union_args[:3], query_positions, *union_args[3:])
            adaptive_args = (*attention_args[:-1], *extra, attention_args[-1])

            def compute():
                full_group(*attention_args[:-1], b["batch_route"], attention_args[-1])
                split_group(*adaptive_args)

        else:
            union = _compile_union(b["num_region_bins"], capacity, key, 2)
            attention = compile_prefill_sm90(capacity, key, self.logical_q_heads)

            def compute():
                attention(*attention_args)

        def prepare():
            union(*union_args)

        def total():
            prepare()
            compute()

        return dict(total=total, union=prepare, attention=compute)

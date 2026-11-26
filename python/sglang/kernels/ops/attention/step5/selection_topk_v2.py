# SPDX-License-Identifier: Apache-2.0
"""Step5 region selection through the DeepSeek-V4 top-k v2 kernel."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)
from sglang.kernels.ops.attention.step5 import options as step5_options
from sglang.kernels.ops.attention.step5.selection_triton import launch as pack_regions

STEP5_HISTORY_REGIONS = 512


@triton.jit
def _prepare_history_lengths(Positions, Requests, Lengths, ROWS: tl.constexpr):
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    position = tl.load(Positions + row, row < ROWS, other=0)
    request = tl.load(Requests + row, row < ROWS, other=0)
    tl.store(Lengths + row, tl.where(request > 0, position // 8, 0), row < ROWS)


def topkv2_score_width(score_width: int) -> int:
    return (score_width + 3) // 4 * 4


def can_use_step5_selection_topk_v2(
    device: torch.device, rows: int, score_width: int
) -> bool:
    if (
        not step5_options.TOPK_V2
        or device.type != "cuda"
        or torch.version.hip is not None
        or not is_sail_runtime()
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        return False
    if score_width <= STEP5_HISTORY_REGIONS:
        return False
    if rows > 512:
        return True
    # PPU 1.7 does not implement the DSMEM cluster path correctly. The host
    # chooses it from the batch size and row width, before the plan is read.
    cluster_floor = 32768 if rows <= 15 else 65536
    return topkv2_score_width(score_width) <= cluster_floor


def step5_select_regions_topk_v2(
    scores: torch.Tensor,
    positions: torch.Tensor,
    row_to_req: torch.Tensor,
    packed: torch.Tensor,
    counts: torch.Tensor,
    *,
    req_to_token: torch.Tensor,
    causal_lengths: torch.Tensor,
    history_lengths: torch.Tensor,
    topk_ids: torch.Tensor,
    region_ids: torch.Tensor,
    history_ready: bool = False,
) -> None:
    if not history_ready:
        _prepare_history_lengths[(triton.cdiv(positions.numel(), 128),)](
            positions, row_to_req, history_lengths, positions.numel(), num_warps=4
        )
    plan = plan_topk_v2(history_lengths)
    topk_transform_paged_v2(scores, history_lengths, None, topk_ids, 1, plan)
    pack_regions(
        topk_ids,
        positions,
        row_to_req,
        region_ids,
        counts,
        selected_k=STEP5_HISTORY_REGIONS,
        req_to_token=req_to_token,
        packed=packed,
        causal_lengths=causal_lengths,
    )

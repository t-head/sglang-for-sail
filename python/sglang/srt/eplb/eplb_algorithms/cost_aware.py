"""Cost-aware EPLB on CPU. Layouts have shape [layer, rank, local slot].

The search changes only the proposed layout. The existing mover installs the
winning placement once per layer. Kernel selection stays with the backend.
"""

from collections.abc import Iterator

import numpy as np
import torch

from .deepseek import replicate_experts

# Relative cost of one full-rank install vs. one MoE layer, calibrated on
# DeepSeek V4.1 Flash EP16.
_FULL_INSTALL_US = 2000
_LAYER_US = 203
_SEARCH_ROUNDS = (1, 2, 4, 6)
_SCALE = 1 << 16
# One int64 search array of this size takes 32 MiB. Bound the number
# of layers processed together for long recorder windows and wide EP.
_MAX_WORK_ITEMS = 4 * 1024 * 1024


def validate_topology(experts: int, slots: int, ranks: int, num_nodes: int) -> None:
    if ranks <= 0 or slots % ranks or not 0 < slots // ranks <= experts <= slots:
        raise ValueError(
            "Cost-aware EPLB requires equal slots per rank, at least one slot per "
            "expert and at most one copy per rank "
            f"(experts={experts}, slots={slots}, EP={ranks})"
        )
    if num_nodes <= 0 or ranks % num_nodes:
        raise ValueError(
            f"Cost-aware EPLB requires EP={ranks} to be divisible by nnodes={num_nodes}"
        )


def _workload(history: torch.Tensor) -> np.ndarray:
    """Keep a nonempty batch shape only when it covers a strict majority."""
    totals = history.sum((1, 2))
    sizes, freq = torch.unique(totals, return_counts=True)
    i = freq.argmax()
    if sizes[i] > 0 and 2 * freq[i] > len(history):
        history = history[totals == sizes[i]]
    return history.numpy()


def _copy_counts(weights: np.ndarray, slots: int, limit: int) -> np.ndarray:
    """Cap DeepSeek's allocation and spend all excess copies on eligible owners."""
    demand = torch.from_numpy(weights)
    demand = demand.masked_fill(demand.sum(1, keepdim=True) == 0, 1)
    _, _, copies = replicate_experts(demand, slots)
    copies.clamp_(max=limit)
    missing = slots - copies.sum(1)
    for _ in range(int(missing.max())):
        priority = (demand / copies).masked_fill_(copies == limit, -1)
        copies.scatter_add_(
            1, priority.argmax(1, keepdim=True), (missing > 0).long()[:, None]
        )
        missing -= 1
    return copies.numpy()


def _reserve_replicas(
    old: np.ndarray, copies: np.ndarray, weights: np.ndarray, nodes: int
) -> np.ndarray:
    """Reserve distinct owners, preferring existing owners at equal occupancy."""
    layers, ranks, width = old.shape
    per_node = ranks // nodes
    layout = np.full_like(old, -1)
    for layer in range(layers):
        used = np.zeros(ranks, dtype=np.int64)
        pressure = np.zeros_like(used)
        replicas = np.flatnonzero(copies[layer] > 1)
        for expert in replicas[np.argsort(-weights[layer, replicas], kind="stable")]:
            n = int(copies[layer, expert])
            resident = (old[layer] == expert).any(1)
            order = np.lexsort((pressure, ~resident, used))
            order = order[used[order] < width]
            # A remote sender picks the first local copy if the node has
            # some but not all owners. Prefer one per node or all on one node.
            if n <= nodes:
                _, first = np.unique(order // per_node, return_index=True)
                owners = order[np.sort(first)[:n]]
            else:
                groups = [order[order // per_node == node][:n] for node in range(nodes)]
                owners = min(
                    (g for g in groups if len(g) == n),
                    key=lambda g: (
                        used[g].sum(),
                        -resident[g].sum(),
                        pressure[g].sum(),
                    ),
                    default=order[:0],
                )
            if len(owners) < n:
                # Dense replica budgets may make the preferred topology
                # impossible. Consecutive copies assigned cyclically are
                # distinct because no expert has more copies than ranks.
                ids = np.repeat(np.arange(copies.shape[1]), copies[layer])
                layout[layer] = ids.reshape(width, ranks).T
                break
            layout[layer, owners, used[owners]] = expert
            pressure[owners] += weights[layer, expert] // n
            used[owners] += 1
        else:
            layout[layer][layout[layer] < 0] = np.flatnonzero(copies[layer] == 1)
    return layout


def _reuse_owners(old: np.ndarray, layout: np.ndarray, copies: np.ndarray) -> None:
    """Keep single-owner experts on a prior rank, filling gaps with overflow."""
    layers, ranks, width = old.shape
    ids = old.reshape(layers, -1)
    slots = np.arange(ranks * width)
    layer = np.arange(layers)[:, None]
    # A formerly replicated expert must be placed exactly once.
    first = np.full_like(copies, ranks * width)
    np.minimum.at(first, (layer, ids), slots)
    single = (copies[layer, ids] == 1) & (first[layer, ids] == slots)
    single = single.reshape(old.shape)
    free = copies[layer[:, :, None], layout] == 1
    stay = single & (single.cumsum(2) <= free.sum(2, keepdims=True))
    keep = free & (free.cumsum(2) <= stay.sum(2, keepdims=True))
    layout[keep] = old[stay]
    layout[free & ~keep] = old[single & ~stay]


def _align_slots(old: np.ndarray, layout: np.ndarray) -> np.ndarray:
    """Preserve the exact slot of every retained weight, including a former replica."""
    match = old[..., :, None] == layout[..., None, :]
    # A checkpoint can have duplicate local copies. Keep just the first.
    keep = (match & (match.cumsum(axis=2) == 1)).any(3)
    aligned = old.copy()
    aligned[~keep] = layout[~match.any(2)]
    return aligned


def _maps(layout: np.ndarray, experts: int):
    """Build the EPLB maps in physical slot order for deterministic routing."""
    physical = torch.from_numpy(layout.reshape(len(layout), -1))
    counts = torch.zeros((len(layout), experts), dtype=torch.long)
    counts.scatter_add_(1, physical, torch.ones_like(physical))
    order = physical.argsort(dim=1, stable=True)
    start = (counts.cumsum(1) - counts).gather(1, physical)
    offset = order.argsort(dim=1) - start
    logical = torch.full((*counts.shape, int(counts.max())), -1, dtype=torch.long)
    logical[torch.arange(len(layout))[:, None], physical, offset] = torch.arange(
        physical.size(1)
    )
    return physical, logical, counts


def _add_tiling_cost(slot_work: np.ndarray, ranks: int) -> None:
    # TODO: Account for grouped GEMM tiling when the expert shapes, data types
    # and backend's tile selection policy are available to the planner.
    pass


def _slot_work(
    series: np.ndarray,
    layout: np.ndarray,
    nodes: int,
    static_dispatch: bool,
    prefer_same_node: bool,
    first_layer: int = 0,
) -> np.ndarray:
    """Estimate per-slot traffic in units of 1 / ranks of a token per step."""
    from sglang.srt.eplb.expert_location import (
        _compute_logical_to_rank_dispatch_physical_map_python,
    )

    layers, ranks, width = layout.shape
    idx = np.arange(layers)[:, None, None], layout
    rows = series[idx]
    _, logical, counts = _maps(layout, series.shape[1])
    if static_dispatch:
        # Reuse the serving dispatcher's exact sender assignments. Assume
        # similar demand per sender since the recorder stores global counts.
        ids = _compute_logical_to_rank_dispatch_physical_map_python(
            logical,
            ranks,
            ranks * width,
            None,
            num_nodes=nodes,
            prefer_same_node=prefer_same_node,
            first_layer=first_layer,
        ).flatten(1)
        sources = torch.zeros((layers, ranks * width), dtype=torch.long)
        sources.scatter_add_(1, ids, torch.ones_like(ids))
        rows *= sources.numpy().reshape(*layout.shape, 1)
    else:
        divisor = counts.numpy()[idx][..., None]
        rows = (rows * ranks + divisor // 2) // divisor
    _add_tiling_cost(rows, ranks)
    return rows


def _swaps(work: np.ndarray, single: np.ndarray) -> Iterator[tuple[tuple, tuple]]:
    """Pair lightly and heavily loaded ranks and minimize their load gap."""
    layers, ranks, width = single.shape
    score = work.sum(-1)
    layer = np.arange(layers)[:, None]
    for _ in range(_SEARCH_ROUNDS[-1]):
        loads = score.sum(2)
        order = np.argsort(loads, axis=1, kind="stable")
        a = order[:, : ranks // 2]
        b = order[:, ::-1][:, : ranks // 2]
        left, right = (layer, a), (layer, b)
        # Swapping experts transfers the difference in their loads from
        # one rank to the other. Only move single-owner experts.
        gap = loads[right] - loads[left]
        shift = score[right][:, :, None, :] - score[left][..., None]
        remaining = np.abs(gap[..., None, None] - 2 * shift)
        allowed = single[left][..., None] & single[right][:, :, None, :]
        remaining[~allowed] = np.iinfo(remaining.dtype).max
        remaining = remaining.reshape(layers, ranks // 2, width * width)
        pick = remaining.argmin(-1)
        i, j = np.where(
            np.take_along_axis(remaining, pick[..., None], -1)[..., 0] < gap
        )
        lhs = i, a[i, j], pick[i, j] // width
        rhs = i, b[i, j], pick[i, j] % width
        score[lhs], score[rhs] = score[rhs], score[lhs]
        yield lhs, rhs


def _peak(totals: np.ndarray, traffic: np.ndarray) -> np.ndarray:
    """Average the busiest rank's load relative to the mean rank each step."""
    # Slot totals are scaled by the rank count, so divide by global tokens.
    peaks = totals.max(1) * _SCALE // traffic
    return peaks.sum(-1) // peaks.shape[-1]


def rebalance_experts(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
    num_nodes: int,
    *,
    old_map: torch.Tensor | None,
    static_dispatch: bool,
    prefer_same_node: bool,
    rebalance_interval: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select one placement per layer, including keeping the current layout."""
    history = tokens_per_expert.cpu()
    if history.dtype not in (torch.int32, torch.int64):
        history = history.long()
    if history.ndim != 3 or not all(history.shape) or (history < 0).any():
        raise ValueError("Expected nonnegative counts shaped [steps, layers, experts]")
    _, layers, experts = history.shape
    slots, width = num_physical_experts, num_local_physical_experts
    if width <= 0 or slots % width:
        raise ValueError("Expected equal positive slot counts across EP ranks")
    ranks = slots // width
    validate_topology(experts, slots, ranks, num_nodes)
    if rebalance_interval < 0:
        raise ValueError("Expected a nonnegative rebalance interval")
    old = np.full((layers, ranks, width), -1, dtype=np.int64)
    if old_map is not None:
        if old_map.shape != (layers, slots):
            raise ValueError(
                "Expected the previous map to match the layer and slot counts"
            )
        old = old_map.to(device="cpu", dtype=torch.long).numpy().reshape(old.shape)
        if old.min() < 0 or old.max() >= experts or (_maps(old, experts)[2] == 0).any():
            raise ValueError("The previous placement must cover all logical experts")

    h = _workload(history)
    chunk = max(1, _MAX_WORK_ITEMS // (slots * max(len(h), width)))
    best = np.empty_like(old)
    for start in range(0, layers, chunk):
        section = slice(start, start + chunk)
        series = np.ascontiguousarray(h[:, section].transpose(1, 2, 0), dtype=np.int64)
        best[section] = _plan_layers(
            series,
            old[section],
            has_current=old_map is not None,
            num_nodes=num_nodes,
            static_dispatch=static_dispatch,
            prefer_same_node=prefer_same_node,
            first_layer=start,
            lifetime=rebalance_interval + layers,
        )
    return _maps(best, experts)


def _plan_layers(
    series: np.ndarray,
    old: np.ndarray,
    *,
    has_current: bool,
    num_nodes: int,
    static_dispatch: bool,
    prefer_same_node: bool,
    first_layer: int,
    lifetime: int,
) -> np.ndarray:
    layers, ranks, width = old.shape
    slots = ranks * width
    experts = series.shape[1]
    weights = series.sum(-1)
    # Flatten topology if senders do not prefer a node. Relax the cap
    # for dense budgets that require more than one copy on multiple nodes.
    nodes = num_nodes if static_dispatch and prefer_same_node else 1
    limit = max(nodes, ranks // nodes)
    copies = _copy_counts(weights, slots, limit if slots <= limit * experts else ranks)
    layout = _reserve_replicas(old, copies, weights, nodes)
    if has_current:
        _reuse_owners(old, layout, copies)

    # Use the same normalization for the current and proposed layouts.
    traffic = np.maximum(1, series.sum(1))
    best = old.copy()
    best_cost = np.full(layers, np.iinfo(np.int64).max, dtype=np.int64)
    if has_current:
        prior = _slot_work(
            series, old, nodes, static_dispatch, prefer_same_node, first_layer
        )
        best_cost = _peak(prior.sum(2), traffic) * _LAYER_US * lifetime
        del prior
        duplicates = (np.diff(np.sort(old), axis=2) == 0).any((1, 2))
        best_cost[duplicates] = np.iinfo(np.int64).max

    work = _slot_work(
        series, layout, nodes, static_dispatch, prefer_same_node, first_layer
    )
    totals = work.sum(2)

    def consider() -> None:
        candidate = layout if not has_current else _align_slots(old, layout)
        cost = _peak(totals, traffic) * _LAYER_US * lifetime
        if has_current:
            writes = (candidate != old).sum(2).max(1)
            cost += writes * _FULL_INSTALL_US * _SCALE // width
        better = cost < best_cost
        best[better] = candidate[better]
        best_cost[better] = cost[better]

    consider()
    single = copies[np.arange(layers)[:, None, None], layout] == 1
    for iteration, (left, right) in enumerate(_swaps(work, single), 1):
        # A single owner receives every source, so its entire per-step
        # history follows the weight. Each rank participates at most once.
        layout[left], layout[right] = layout[right], layout[left]
        diff = work[right] - work[left]
        totals[left[:2]] += diff
        totals[right[:2]] -= diff
        work[left], work[right] = work[right], work[left]
        if iteration in _SEARCH_ROUNDS:
            consider()
    return best

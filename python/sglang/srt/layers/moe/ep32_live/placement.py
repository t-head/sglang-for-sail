"""History only. Physical 448-to-logical 384, 32 owners in four contiguous nodes."""

import numpy as np

BASE = np.arange(448, dtype=np.int32) % 384


def logical(v):
    assert v.shape == (4, 448)
    out = v[:, :384].astype(float).copy()
    out[:, :64] += v[:, 384:]
    return out


def place(x, m):
    # Allocate one copy per expert. Split tails whose predicted rows reach tile edges.
    load = x.sum(0)
    counts = np.ones(384, np.int32)
    for _ in range(64):
        own = load / counts
        # Penalize overload on the slowest ranks, including the first extra GEMM tile.
        merit = own + np.maximum(own - 240, 0) * 0.5
        merit[counts >= 20] = -1
        counts[merit.argmax()] += 1
    share = load / counts
    # Group replicas in different physical ranks and prefer their closest node.
    need = np.repeat(np.arange(384), counts)
    order = np.argsort(-share[need], kind="stable")
    chosen = np.full((32, 14), -1, np.int32)
    bins = np.zeros(32)
    last = np.zeros(32, np.int32)
    local = np.zeros((4, 384))
    seen = np.zeros((32, 384), bool)
    per = 6 * m
    for expert in need[order]:
        weight = share[expert]
        affinity = np.clip(x[:, expert] - local[:, expert], 0, weight)
        traffic = np.repeat(affinity, 8)
        cost = bins + last * (per * 0.05 / 14) - traffic * 0.14
        cost[seen[:, expert] | (last == 14)] = np.inf
        i = int(cost.argmin())
        assert np.isfinite(cost[i])
        local[i // 8, expert] += weight
        chosen[i, last[i]] = expert
        seen[i, expert] = True
        last[i] += 1
        bins[i] += weight + max(0, np.ceil(weight / 256) - 1) * 95
    assert (last == 14).all() and (chosen >= 0).all()
    # Preserve a slot when the matching weight already exists on the target.
    for k, v in enumerate(chosen):
        prev = BASE[k * 14 : k * 14 + 14]
        for i, e in enumerate(prev):
            j = np.flatnonzero(e == v)
            if j.size:
                v[i], v[j[0]] = v[j[0]], v[i]
    target = chosen.ravel()
    assert (np.bincount(target, minlength=384) == counts).all()
    return target


def table(x, target, m):
    # Equal expected quota for replicas. Fill node-local demand first. Remaining
    # remote demand is split proportionally; source lanes use staggered cyclic slots.
    out = np.empty((4, m, 449), np.int32)
    out[:, :, -1] = -1
    for e in range(384):
        slots = np.flatnonzero(target == e)
        old = [e, e + 384] if e < 64 else [e]
        if len(slots) == 1:
            for v in old:
                out[:, :, v] = slots[0]
            continue
        demand = x[:, e].copy() + 1e-8
        supply = np.full(len(slots), demand.sum() / len(slots))
        near = np.arange(4)[:, None] == slots[None, :] // 112
        local = (
            np.minimum(demand / np.maximum(near.sum(1), 1), supply[0])[:, None] * near
        )
        remainder = (supply - local.sum(0)).clip(0)
        remote = (demand - local.sum(1)).clip(0)
        shares = local + np.outer(remote, remainder) / max(remote.sum(), 1e-18)
        for h in range(4):
            ratio = shares[h] / shares[h].sum()
            # The row permutation keeps the original row in place; only the slot changes.
            point = ((np.arange(m) * 101 + e * 29 + h * 13) % m + 0.5) / m
            hit = slots[np.searchsorted(ratio.cumsum(), point)]
            for v in old:
                out[h, :, v] = hit
    assert np.array_equal(
        target[out[:, :, :448]], np.broadcast_to(BASE, out[:, :, :448].shape)
    )
    return out

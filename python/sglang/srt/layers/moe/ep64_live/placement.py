"""Local, parameterized CPU planning. Input is a training histogram only."""

import numpy as np

BASE = np.arange(448, dtype=np.int32) % 384


def logical(x):
    assert x.shape in ((4, 448), (8, 448)) and (x >= 0).all() and np.isfinite(x).all()
    z = x[:, :384].astype(np.float64).copy()
    z[:, :64] += x[:, 384:]
    return z


def place(x, m):
    nodes, cols = x.shape
    assert nodes in (4, 8) and cols == 384 and m == 256
    assert np.all(np.isfinite(x)) and x.min() >= 0
    ranks = 8 * nodes
    local = 448 // ranks
    load = x.sum(0)
    counts = np.ones(384, np.int32)
    for _ in range(64):
        share = load / counts
        merit = share + 0.5 * np.maximum(share - 240, 0)
        merit[counts >= 20] = -1
        counts[merit.argmax()] += 1
    share = load / counts
    labels = np.repeat(np.arange(384), counts)
    order = np.argsort(-share[labels], kind="stable")
    owners = np.full((ranks, local), -1, np.int32)
    cost = np.zeros(ranks)
    pos = np.zeros(ranks, np.int32)
    committed = np.zeros((nodes, 384))
    seen = np.zeros((ranks, 384), bool)
    for expert in labels[order]:
        weight = share[expert]
        near = np.clip(x[:, expert] - committed[:, expert], 0, weight)
        score = cost + pos * (6 * m * 0.05 / local) - np.repeat(near, 8) * 0.14
        score[seen[:, expert] | (pos == local)] = np.inf
        r = int(score.argmin())
        if not np.isfinite(score[r]):
            # All copies of an expert are contiguous in work order. A stride of
            # ranks therefore cannot assign two copies to the same rank.
            owners = labels[order].reshape(local, ranks).T.astype(np.int32).copy()
            break
        committed[r // 8, expert] += weight
        owners[r, pos[r]] = expert
        seen[r, expert] = True
        pos[r] += 1
        cost[r] += weight + max(0, np.ceil(weight / 256) - 1) * 95
    assert np.array_equal(np.bincount(owners.ravel()), counts)
    assert (np.diff(np.sort(owners, axis=1), axis=1) > 0).all()
    for i, row in enumerate(owners):
        for j, e in enumerate(BASE[i * local : (i + 1) * local]):
            z = np.flatnonzero(e == row)
            if z.size:
                row[j], row[z[0]] = row[z[0]], row[j]
    return owners.ravel()


def table(x, target, m):
    nodes = x.shape[0]
    assert nodes in (4, 8) and m == 256 and x.shape == (nodes, 384)
    assert target.shape == (448,) and target.min() >= 0 and target.max() < 384
    out = np.full((nodes, m, 449), -1, np.int32)
    for e in range(384):
        slots = np.flatnonzero(target == e)
        assert len(slots) > 0
        old = [e, e + 384] if e < 64 else [e]
        if len(slots) == 1:
            for v in old:
                out[:, :, v] = slots[0]
            continue
        demand = x[:, e].copy() + 1e-8
        supply = np.full(len(slots), demand.sum() / len(slots))
        near = np.arange(nodes)[:, None] == slots[None, :] // (448 // nodes)
        local = (
            np.minimum(demand / np.maximum(near.sum(1), 1), supply[0])[:, None] * near
        )
        remainder = (supply - local.sum(0)).clip(0)
        remote = (demand - local.sum(1)).clip(0)
        shares = local + np.outer(remote, remainder) / max(remote.sum(), 1e-18)
        for h in range(nodes):
            ratio = shares[h] / shares[h].sum()
            point = ((np.arange(m) * 101 + e * 29 + h * 13) % m + 0.5) / m
            hit = slots[np.searchsorted(ratio.cumsum(), point)]
            for v in old:
                out[h, :, v] = hit
    assert (
        out[:, :, :448].min() >= 0 and out.max() < 448 and (out[:, :, 448] == -1).all()
    )
    assert np.array_equal(
        target[out[:, :, :448]], np.broadcast_to(BASE, out[:, :, :448].shape)
    )
    return out

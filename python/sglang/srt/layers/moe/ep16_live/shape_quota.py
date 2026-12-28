"""Rescale recent per-expert counts for concurrent batch shapes. Never migrate another weight."""

import numpy as np

from .block import cost, quota


def scaled_quota(counts, new, cut=96):
    c = np.bincount(new, minlength=384)
    q = counts[new] / c[new]
    # Single-source an infrequent duplicate only when there is rank headroom.
    dup = np.flatnonzero((c > 1) & (counts > 0))
    small = dup[counts[dup] <= cut]
    q[np.isin(new, small)] = 0
    load = cost(q).reshape(16, 28).sum(-1)
    for e in small[np.lexsort((small, -counts[small]))]:
        slots = np.flatnonzero(new == e)
        pick = slots[np.argmin(load[slots // 28])]
        q[pick] = counts[e]
        load[pick // 28] += cost(counts[e])
    large = dup[counts[dup] > cut]
    indices = np.flatnonzero(np.isin(new, large))
    i, j = np.where(
        (new[indices, None] == new[None, indices])
        & (indices[:, None] != indices[None, :])
    )
    src, dst = indices[i], indices[j]
    # Local relaxation. Only move within existing duplicate sets, preserve mass.
    for it in range(32):
        gap = load[src // 28] - load[dst // 28]
        keep = (gap > 10) & (q[src] > 0)
        if not keep.any():
            break
        a, b = src[keep], dst[keep]
        step = np.minimum(
            q[a, None],
            np.maximum(
                0, gap[keep, None] * np.array([0.16, 0.28, 0.42, 0.54, 0.72, 1.0])
            ),
        )
        take = cost(q[a, None]) - cost(q[a, None] - step)
        add = cost(q[b, None] + step) - cost(q[b, None])
        benefit = np.minimum(take, gap[keep, None] - add) + 0.35 * (take - add)
        idx = np.unravel_index(benefit.argmax(), benefit.shape)
        if benefit[idx] < 4:
            break
        s, d = a[idx[0]], b[idx[0]]
        q[s] -= step[idx]
        q[d] += step[idx]
        load[s // 28] -= take[idx]
        load[d // 28] += add[idx]
    assert np.allclose(np.bincount(new, weights=q, minlength=384), counts)
    return q


def rows_quota(c, t):
    mult = np.bincount(t, minlength=len(c))
    q = c[t] / mult[t]
    ix = np.flatnonzero(mult[t] > 1)
    i, j = np.where((t[ix][:, None] == t[ix]) & (ix[:, None] // 28 != ix // 28))
    a, b = ix[i], ix[j]
    cost0 = lambda x: x + 25 * np.minimum(x / 4.0, 1.0) + 12 * np.minimum(x / 64.0, 1.0)
    for k in range(64):
        load = cost0(q).reshape(16, 28).sum(1)
        gap = load[a // 28] - load[b // 28]
        move = np.minimum(q[a], 0.5 * np.maximum(0, gap))
        gain = np.minimum(
            cost0(q[a]) - cost0(q[a] - move), gap + cost0(q[b]) - cost0(q[b] + move)
        )
        value = gain / (load.max() - load[a // 28] + 200)
        if not len(value) or value.max() < 0.015:
            break
        z = value.argmax()
        q[a[z]] -= move[z]
        q[b[z]] += move[z]
    assert np.allclose(np.bincount(t, weights=q, minlength=len(c)), c)
    return q


def choose_quota(basecounts, t, rows, mode):
    if mode == "default":
        return quota(basecounts, t, 48)
    c = basecounts * (rows / 256.0)
    if mode == "scaled":
        return scaled_quota(c, t, 48)
    if mode == "rows":
        return rows_quota(c, t)
    raise ValueError(mode)

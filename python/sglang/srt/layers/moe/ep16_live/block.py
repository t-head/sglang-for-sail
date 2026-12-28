import numpy as np


def cost(x):
    # Smoothed cost in equivalent rows. Expect stores and dispatch to scale
    # with rows, L1 with M256 tasks, and L2 with M128 tasks.
    def tiles(b):
        return np.floor(x / b) + np.minimum(1, (x % b) / np.where(x < b, 2.0, 40.0))

    return x + 100 * tiles(256) + 48 * tiles(128)


def quota(counts, new, cut=96):
    c = np.bincount(new, minlength=384)
    q = counts[new] / c[new]
    # Single-source an infrequent duplicate only when there is rank headroom.
    dup = np.flatnonzero((c > 1) & (counts > 0))
    small = dup[counts[dup] <= cut]
    q[np.isin(new, small)] = 0
    load = cost(q).reshape(16, 28).sum(-1)
    for e in small[np.argsort(-counts[small])]:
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

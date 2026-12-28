"""Computes per-replica quotas from past counts. No changes to weights or source order."""

import numpy as np


def penalty(x):
    # smooth M128 panel count, suppress tiny replicas
    return x + 52 * np.minimum(x / 4, 1) + 26 * np.clip((x - 90) / 50, 0, 1)


def quotas(counts, new, rounds=6):
    copies = np.bincount(new, minlength=384)
    q = counts[new] / copies[new]
    pos = np.flatnonzero(copies[new] > 1)
    eq = (new[pos, None] == new[None, pos]) & (pos[:, None] != pos[None, :])
    src, dst = (pos[i] for i in np.where(eq))
    if not len(src):
        return q
    # Transfer quota on the same expert toward a lower-cost destination.
    for _ in range(rounds):
        for i in range(16):
            load = penalty(q).reshape(16, 28).sum(1)
            a, b = src[src // 28 == i], dst[src // 28 == i]
            if not len(a):
                continue
            gap = load[i] - load[b // 28]
            amt = np.minimum(q[a], np.maximum(0, gap * 0.48))
            amt = np.where((q[a] <= 96) & (gap >= q[a] + 40), q[a], amt)
            left = load[i] + penalty(q[a] - amt) - penalty(q[a])
            right = load[b // 28] + penalty(q[b] + amt) - penalty(q[b])
            score = load[i] - np.maximum(left, right)
            j = score.argmax()
            if score[j] < 6:
                continue
            q[a[j]] -= amt[j]
            q[b[j]] += amt[j]
    assert np.allclose(np.bincount(new, weights=q, minlength=384), counts)
    return q


def make(base, new, q, node=None, rank_id=None):
    assert rank_id is None or 0 <= rank_id < 16
    out = np.broadcast_to(
        np.arange(449, dtype=np.int32), (16 if rank_id is None else 1, 256, 449)
    ).copy()
    out[:, :, 448] = -1
    for e in np.unique(
        np.r_[base[base != new], new[base != new], np.flatnonzero(np.bincount(new) > 1)]
    ):
        slots = np.flatnonzero(new == e)
        old = np.flatnonzero(base == e)
        if len(slots) == 1:
            out[:, :, old] = slots[0]
            continue
        w = q[slots]
        if w.sum() == 0:
            w = np.ones_like(w)
        w = w / w.sum()
        for i in range(2):
            v = w.copy()
            if node is not None:
                totals = node[:, old].sum(1)
                frac = totals[i] / max(1, totals.sum())
                here = slots // 224 == i
                mass = v[here].sum()
                if 0 < mass < 1 and frac > 0:
                    local = min(1, mass / frac)
                    v[here] *= local / mass
                    v[~here] *= (1 - local) / (1 - mass)
            for rank in range(8 * i, 8 * i + 8):
                if rank_id is not None and rank != rank_id:
                    continue
                perm = np.random.default_rng(int(e) * 16 + rank).permutation(256)
                pick = np.searchsorted(np.cumsum(v), (perm + 0.5) / 256, side="right")
                out[rank if rank_id is None else 0][:, old] = slots[pick, None]
    assert (new[out[:, :, :448]] == base).all()
    return out if rank_id is None else out[0]

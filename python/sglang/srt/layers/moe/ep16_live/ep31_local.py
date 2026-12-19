"""Only past 16 admission frames. Penalize ranks whose expert loads rise together."""

import numpy as np


def rows23(x):
    # A continuous envelope of expected cost, not an achieved runtime.
    # Rank with highest bottleneck work has the largest remaining tail.
    a = x // 256
    tail = x - 256 * a

    def ramp(b):
        s = 2 + np.sqrt(x + 0.004 * x * x)
        return np.clip(0.5 + (tail - b) / (2 * s), 0, 1)

    open_tile = np.minimum(1, tail / 5)
    return (
        x * 0.60
        + 0.40
        * (
            256 * a
            + open_tile * 32
            + 32 * ramp(32)
            + 64 * ramp(64)
            + 32 * ramp(128)
            + 32 * ramp(160)
            + 64 * ramp(192)
        )
        + 76 * (a + open_tile)
    )


"""Assign both hosts local copies for the calibration window's hot experts.
Only online node counts are read. No layer indices, current token order or replay samples.
"""
import numpy as np


def region(node, base):
    assert np.array_equal(base, np.arange(448) % 384) and node.shape == (2, 448)
    assert np.all(node >= 0) and (node.sum(-1) == 8 * 16 * 256 * 6).all()
    g = np.stack([np.bincount(base, weights=x, minlength=384) for x in node]) / 4
    return g


def assign(node, base, wide=30, *, strata46=False):
    assert 16 <= wide <= 56
    g = region(node, base)
    total = g.sum(0)
    ids = np.argsort(-total, kind="stable")
    hot = ids[:wide]
    # Activate the largest hot set on both hosts. Spend remaining capacity
    # on the most expensive per-copy projections independently on each host.
    freq = g[:, hot]
    copies = np.ones((2, wide), np.int32)
    for step in range(64 - wide):
        i, j = np.unravel_index(
            np.where(copies < 7, freq / copies, -1).argmax(), freq.shape
        )
        copies[i, j] += 1
    # Every non-hot singleton is retained if possible. Make holes for
    # work distribution and keep the rank boundary exactly 28 slots.
    t = np.array(base, copy=True).reshape(16, 28)
    t.ravel()[384:] = -1
    t.ravel()[hot] = -1
    spare = (t < 0).sum(1)
    native = np.zeros((16, 384), dtype=bool)
    native[np.arange(448) // 28, base] = True
    evicted = []
    for h in range(2):
        need = int(copies[h].sum())
        for r in range(h * 8, h * 8 + 8):
            floor = int(np.ceil(need / 8.0)) + 1
            remove = max(0, floor - spare[r])
            if remove:
                positions = np.flatnonzero(t[r] >= 0)
                ordered = positions[np.argsort(total[t[r, positions]], kind="stable")]
                if strata46:
                    # Spread evictions across the load distribution. Pulling
                    # only the coldest starves the ranks with no native slots.
                    cut = ordered[
                        ((2 * np.arange(remove) + 1) * len(ordered)) // (2 * remove)
                    ]
                else:
                    cut = ordered[:remove]
                evicted.extend(t[r, cut])
                t[r, cut] = -1
    z = t.clip(min=0)
    cold = t >= 0
    loads = (
        (rows23(total[z]) + 0.22 * g[1 - (np.arange(16) // 8)[:, None], z]) * cold
    ).sum(1)
    # Largest tasks first, freeze only the host for a replicated expert.
    jobs = []
    for h in range(2):
        for j, e in enumerate(hot):
            k = int(copies[h, j])
            jobs.append((freq[h, j] / k, int(e), h, k))
    jobs.sort(key=lambda j: -j[0])
    work = rows23(np.array([j[0] for j in jobs]))
    room = [list(np.flatnonzero(x < 0)[::-1]) for x in t]
    for (_, e, h, k), cost in zip(jobs, work):
        order = sorted(
            (r for r in range(h * 8, h * 8 + 8) if room[r]),
            key=lambda r: loads[r] - 230.0 * native[r, e],
        )
        assert len(order) >= k
        for r in order[:k]:
            t[r, room[r].pop()] = e
            loads[r] += cost
    # The remaining holes can absorb the displaced low-volume singletons.
    # Use vectorized sorting to avoid a large setup-time loop.
    displaced = np.array(evicted, dtype=int)
    assert len(set(displaced)) == len(displaced)
    if len(displaced):
        d = displaced[np.argsort(-total[displaced], kind="stable")]
        work = rows23(total[d])
        for j, e in enumerate(d):
            r = min(
                (r for r in range(16) if room[r]),
                key=lambda r: loads[r] + 0.22 * g[1 - r // 8, e] - 550.0 * native[r, e],
            )
            t[r, room[r].pop()] = e
            loads[r] += work[j] + 0.22 * g[1 - r // 8, e]
    # Keep any identical panel already on the right physical rank at
    # its original slot. This only permutes slots on the same device.
    assert t.min() >= 0 and np.bincount(t.ravel(), minlength=384).min() == 1
    for w, old in zip(t, base.reshape(16, 28)):
        index = {int(e): v for v, e in enumerate(w)}
        assert len(index) == 28
        for i, e in enumerate(old):
            if e in index and index[e] != i:
                j = index[e]
                index[w[i]] = j
                index[e] = i
                w[i], w[j] = w[j], w[i]
    return t.ravel()


def localquota(node, base, t, rows):
    g = region(node, base) * (rows / 1024.0)
    assert rows in (256, 512, 1024)
    mult = np.stack([np.bincount(x, minlength=384) for x in t.reshape(2, 224)])
    side = np.arange(448) // 224
    q = np.where(mult[1 - side, t] > 0, g[side, t], g.sum(0)[t]) / mult[side, t]
    assert np.allclose(np.bincount(t, weights=q, minlength=384), g.sum(0))
    eligible = np.flatnonzero(mult[side, t] > 1)
    a, b = np.where(
        (t[eligible, None] == t[None, eligible])
        & (side[eligible, None] == side[None, eligible])
        & (eligible[:, None] != eligible[None, :])
    )
    a, b = eligible[a], eligible[b]
    ra, rb = a // 28, b // 28
    assert (ra != rb).all()
    initial = q.copy()
    # Smooth the pressure inside a host. The max transfer is bounded
    # so that obsolete samples cannot starve one physical slot.
    for _ in range(12):
        x = rows23(q)
        work = x.reshape(16, 28).sum(1)
        gap = work[ra] - work[rb]
        transfer = np.minimum(
            np.maximum(0, gap * 0.385), np.maximum(0, q[a] - initial[a] * 0.67)
        )
        gain = np.minimum(
            x[a] - rows23(q[a] - transfer), gap + x[b] - rows23(q[b] + transfer)
        )
        gain -= 0.16 * (work.max() - work[ra])
        if not gain.size or gain.max() < 30:
            break
        j = gain.argmax()
        q[a[j]] -= transfer[j]
        q[b[j]] += transfer[j]
    assert np.all(q >= 0)
    for h in (0, 1):
        k = side == h
        assert np.allclose(
            np.bincount(t[k], weights=q[k], minlength=384),
            np.bincount(t[k], weights=initial[k], minlength=384),
        )
    return q


def destinations(old, new):
    """One collective per distinct donor, even when it has many receivers."""
    assert old.shape == new.shape == (448,) and np.array_equal(
        old, np.arange(448) % 384
    )
    assert (
        new.min() >= 0
        and new.max() < 384
        and np.bincount(new, minlength=384).min() >= 1
    )
    changes = np.flatnonzero(new != old)
    owners = {}
    for dst in changes:
        value = int(new[dst])
        owners.setdefault(value, []).append(int(dst))
    # On the original mapping the first slot is the logical ID itself.
    return tuple((int(e // 28), int(e % 28), tuple(dsts)) for e, dsts in owners.items())


def move31(pairs, old, new, rank, broadcast):
    import torch

    pending = []
    schedule = destinations(old, new)
    for src, loc, receivers in schedule:
        for pair in pairs:
            for item in pair:
                assert item.ndim == 5 and item.shape[0] == 28
                tmp = (
                    item[loc].contiguous().clone()
                    if rank == src
                    else torch.empty_like(
                        item[loc], memory_format=torch.contiguous_format
                    )
                )
                broadcast(tmp, src)
                for dst in receivers:
                    if dst // 28 == rank:
                        pending.append((item[dst % 28], tmp))
    # Every donor has been cloned before any original panel is overwritten.
    for target, value in pending:
        target.copy_(value)


def padded(x, width):
    # Expectation across a symmetric error band at a tile boundary. A slot
    # with only a handful of expected rows can also be empty in a live step.
    k = np.floor(x / width)
    r = x - k * width
    half = np.minimum(0.5 * width, np.sqrt(x + 0.0036 * x * x) + 2.0)
    start = np.clip(0.5 + r / (2 * half), 0.0, 1.0)
    end = np.clip(0.5 + (r - width) / (2 * half), 0.0, 1.0)
    tail = np.where(k == 0, np.maximum(start, -np.expm1(-x)) * (-np.expm1(-x)), start)
    return width * (k + tail + end)


def effective(x):
    # Account for a partial group in L1, the actual 64-row L2 MMA, and
    # schedule overhead per 128-row L2 task. Weight work, not latency.
    return (
        0.28 * x + 0.42 * padded(x, 64) + 0.14 * padded(x, 128) + 0.16 * padded(x, 256)
    )


def quota34(node, base, t, rows):
    if rows == 256:
        return narrow(node, base, t)
    assert rows in (512, 1024)
    g = region(node, base) * (rows / 1024.0)
    side = np.arange(448) // 224
    mult = np.stack([np.bincount(x, minlength=384) for x in t.reshape(2, 224)])
    c = g.sum(0)
    q = np.where(mult[1 - side, t] > 0, g[side, t], c[t]) / mult[side, t]
    initial = q.copy()
    assert np.allclose(np.bincount(t, weights=q, minlength=384), c)
    # Evaluate moves only among the 64 extra copies. Each source first
    # keeps its host's tokens. Relax across the fabric if a hot GPU is left.
    index = np.flatnonzero((mult.sum(0)[t] > 1) & (c[t] > 0.0))
    a, b = np.where(
        (t[index, None] == t[None, index]) & (index[:, None] != index[None, :])
    )
    if not len(a):
        return q
    a, b = index[a], index[b]
    ra, rb = a // 28, b // 28
    assert np.all(ra != rb)
    cross = side[a] != side[b]
    for _ in range(32):
        x = effective(q)
        rank = x.reshape(16, 28).sum(1)
        gap = rank[ra] - rank[rb]
        # Damp the effects of stale observations and sampling variance.
        bound = np.minimum(q[a] - 0.55 * initial[a], 1.50 * initial[b] - q[b])
        bound = np.minimum(bound, np.where(cross, 0.18 * c[t[a]], np.inf))
        step = np.maximum(
            0.0,
            np.minimum(
                bound[:, None], gap[:, None] * np.array([0.25, 0.40, 0.50, 0.62])
            ),
        )
        less = x[a, None] - effective(q[a, None] - step)
        more = effective(q[b, None] + step) - x[b, None]
        gain = np.minimum(less, gap[:, None] - more) + 0.17 * (less - more)
        gain -= 0.10 * (rank.max() - rank[ra, None]) + 0.15 * cross[:, None] * step
        gain = np.where(step >= 3.0, gain, -1.0)
        u, v = np.unravel_index(gain.argmax(), gain.shape)
        if gain[u, v] < 12.0:
            break
        q[a[u]] -= step[u, v]
        q[b[u]] += step[u, v]
    assert np.all(q >= 0) and np.allclose(np.bincount(t, weights=q, minlength=384), c)
    return q


"""Dedicated M256 quotas on a single, large-shape-friendly weight layout."""


def narrow(node, base, t, cap=440):
    g = region(node, base) / 4.0
    c = g.sum(0)
    copies = np.bincount(t, minlength=384)
    q = c[t].copy()
    q[copies[t] > 1] = 0.0

    def pressure(x):
        # Blend tile count and row cost. Approximate the sampling jitter
        # around M128 boundaries and the rounded tail activation.
        k = x / 128.0
        f = np.floor(k)
        sigma = np.clip((np.sqrt(x) + x * 0.055) / 128.0, 0.055, 0.45)
        u = k - f
        w = (
            f
            + np.clip(0.5 + u / (2 * sigma), 0, 1) * (-np.expm1(-x))
            + np.clip(0.5 + (u - 1) / (2 * sigma), 0, 1)
        )
        return 93 * w + 0.54 * x + 28 * (-np.expm1(-x))

    load = pressure(q).reshape(16, 28).sum(1)
    rows = q.reshape(16, 28).sum(1)
    # Give large counts bounded pieces and place the last active singleton
    # on the replica with the most headroom. Keep rare replicas cold.
    for e in np.argsort(-c, kind="stable"):
        if copies[e] == 1 or c[e] <= 0:
            continue
        s = np.flatnonzero(t == e)
        ranks = s // 28
        count = max(int(np.ceil(c[e] / cap)), 1)
        # Consider one extra spread if a rank would otherwise overflow.
        if (rows[ranks].min() + c[e] / count) > 1800:
            count += 1
        num = min(count, len(s))
        scores = load[ranks] + 0.25 * rows[ranks] - 0.08 * g[ranks // 8, e]
        chosen = np.argsort(scores, kind="stable")[:num]
        selected = s[chosen]
        r = ranks[chosen]
        # Project the group to per-rank load. Preserve exact mass.
        initial = c[e] / num
        adjust = np.clip(
            0.28 * (load[r].mean() - load[r]), -0.25 * initial, 0.25 * initial
        )
        v = initial + adjust - adjust.mean()
        q[selected] = v
        rows[r] += v
        load[r] += pressure(v)
    # Dissolve remaining overloads at minimum cost using an idle slot.
    ix = np.flatnonzero(copies[t] > 1)
    a, b = np.where((t[ix, None] == t[None, ix]) & (ix[:, None] != ix[None, :]))
    a, b = ix[a], ix[b]
    ra, rb = a // 28, b // 28
    for _ in range(34):
        w = pressure(q)
        p = w.reshape(16, 28).sum(1) + 0.45 * np.maximum(rows - 1770, 0)
        gap = p[ra] - p[rb]
        amount = np.minimum(
            q[a, None],
            np.maximum(0, gap[:, None] * np.array([0.17, 0.31, 0.43, 0.60, 0.84, 1.0])),
        )
        lhs = q[a, None] - amount
        rhs = q[b, None] + amount
        v = (
            p[ra, None]
            - (w[a, None] - pressure(lhs))
            + 0.45
            * (
                np.maximum(rows[ra, None] - amount - 1770, 0)
                - np.maximum(rows[ra, None] - 1770, 0)
            )
        )
        u = (
            p[rb, None]
            - (w[b, None] - pressure(rhs))
            + 0.45
            * (
                np.maximum(rows[rb, None] + amount - 1770, 0)
                - np.maximum(rows[rb, None] - 1770, 0)
            )
        )
        score = (
            p[ra, None]
            - np.maximum(u, v)
            + 0.28 * (p[ra, None] + p[rb, None] - u - v)
            - 0.10 * (p.max() - p[ra, None])
        )
        score -= 0.025 * amount * (ra // 8 != rb // 8)[:, None]
        good = (amount >= 1) & (rows[rb, None] + amount <= 1910)
        score = np.where(good, score, -1.0)
        i, k = np.unravel_index(score.argmax(), score.shape)
        if score[i, k] < 8:
            break
        q[a[i]] -= amount[i, k]
        q[b[i]] += amount[i, k]
        rows[ra[i]] -= amount[i, k]
        rows[rb[i]] += amount[i, k]
    assert np.allclose(np.bincount(t, weights=q, minlength=384), c) and q.min() >= 0
    return q


def _units46(node, base, t):
    u = region(node, base)
    total = u.sum(0)
    idx = np.arange(448) // 224
    mult = np.stack([np.bincount(x, minlength=384) for x in t.reshape(2, 224)])
    hot = mult.sum(0)[t] > 1
    assert np.all(mult[:, t[hot]] > 0)
    x = np.where(hot, u[idx, t] / mult[idx, t], total[t])
    # Each singleton crosses the fabric for its opposite host only.
    remote = np.where(hot[None, :], 0.0, u[::-1, t])
    return x, hot, remote


def _work46(x, width):
    # Linearized tails around the next boundary, including the probability
    # an expert stays empty when the calibration mass is very small.
    k, r = divmod(x, width)
    d = np.minimum(0.5 * width, np.sqrt(x + 0.004 * x * x) + 2.0)
    return width * np.where(
        (k == 0) & (r < 0.5 * width),
        -np.expm1(-x),
        k
        + np.clip(0.5 + r / (2 * d), 0, 1)
        + np.clip(0.5 + (r - width) / (2 * d), 0, 1),
    )


def _features46(s, b, base, t):
    x, hot, remote = _units46(b, base, t)
    y, _, _ = _units46(s, base, t)
    feat = np.array(
        [
            0.65 * x,
            0.66 * _work46(x, 64),
            0.43 * _work46(x, 128),
            0.22 * _work46(x, 256),
            0.20 * (y - x),
            0.12 * _work46(y / 4, 64) * 4,
            0.04 * _work46(y / 4, 128) * 4,
        ]
    )
    # Endpoints must fit a single set of panels for both graph sizes.
    # Two leading axes select destination host and work feature.
    z = np.broadcast_to(feat, (2,) + feat.shape)
    return np.concatenate((z, 0.60 * remote[:, None, :]), axis=1).transpose(
        0, 2, 1
    ).copy(), hot


def assign46(s, b, base):
    """Two exact live windows (M256 and M1024), width 44, shared layout."""
    old = assign((3 * s + 5 * b) / 8, base, 44, strata46=True)
    z, hot = _features46(s, b, base, old)
    order = np.arange(448).reshape(16, 28)
    host = np.arange(16) // 8
    # Match disjoint ranks with complementary deficits; only singleton
    # experts may change host. Within each host swap copies as well.
    for _ in range(4):
        work = z[host[:, None], order].sum(1)
        target = work.mean(0)
        work -= target
        # Ranks with the largest vector difference have the most room.
        gap = np.square(work[:, None] - work[None, :]).sum(2)
        np.fill_diagonal(gap, -1.0)
        pairs = []
        for _ in range(8):
            ra, rb = divmod(int(gap.argmax()), 16)
            pairs.append((ra, rb))
            gap[[ra, rb], :] = -1.0
            gap[:, [ra, rb]] = -1.0
        a, bidx = np.asarray(pairs).T
        x, y = order[a], order[bidx]
        ha, hb = host[a, None], host[bidx, None]
        same = ha == hb
        collision = old[x[:, :, None]] == old[y[:, None, :]]
        take_a = ~collision.any(2) & (same | ~hot[x])
        take_b = ~collision.any(1) & (same | ~hot[y])
        da = z[ha, y][:, None, :, :] - z[ha, x][:, :, None, :]
        db = z[hb, x][:, :, None, :] - z[hb, y][:, None, :, :]
        gain = -(
            da * (da + 2 * work[a, None, None]) + db * (db + 2 * work[bidx, None, None])
        ).sum(3)
        live = old[order] == base.reshape(16, 28)
        gain -= 2300.0 * (live[a, :, None].astype(float) + live[bidx, None, :])
        gain = np.where(take_a[:, :, None] & take_b[:, None, :], gain, -1.0)
        g = gain.reshape(8, -1)
        i, j = divmod(g.argmax(1), 28)
        ok = g.max(1) > 1600.0
        if not ok.any():
            break
        pa, pb = (a[ok], i[ok]), (bidx[ok], j[ok])
        order[pa], order[pb] = order[pb], order[pa]
    t = old[order.ravel()]
    assert np.all(np.diff(np.sort(t.reshape(16, 28), axis=1), axis=1) > 0)
    assert np.array_equal(np.bincount(t), np.bincount(old))
    return t

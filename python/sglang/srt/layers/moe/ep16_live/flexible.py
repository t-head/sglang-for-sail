import numpy as np

from .block import cost, quota


def relax(x, t, moves):
    t = t.copy()
    q = quota(x, t, 48)
    weights = cost(q)
    rank = np.arange(448) // 28
    for _ in range(moves):
        loads = weights.reshape(16, 28).sum(1)
        owners = np.zeros((384, 16), dtype=bool)
        owners[t, rank] = True
        hi = np.argsort(-loads)[:4]
        a = (28 * hi[:, None] + np.arange(28)[None, :]).ravel()
        b = np.arange(448)
        gap = loads[rank[a], None] - loads[rank]
        delta = weights[a, None] - weights
        ok = (
            (delta > 0)
            & (delta < gap)
            & (~owners[t[a, None], rank])
            & (~owners[t, rank[a, None]])
        )
        gain = np.where(ok, np.minimum(delta, gap - delta) - 0.05 * delta, 0.0)
        best = gain.max(axis=1).reshape(4, 28).max(1)
        if best.max() < 45:
            break
        r = np.where(best >= 45)[0][0]
        i, j = np.unravel_index(gain[r * 28 : r * 28 + 28].argmax(), (28, 448))
        i = hi[r] * 28 + i
        t[[i, j]] = t[[j, i]]
        weights[[i, j]] = weights[[j, i]]
    return t


def spread(x, t, n=1):
    # Open one replaceable slot on ranks without any duplicate. Select
    # donors and replacements only by the calibrated source histogram.
    t = t.copy()
    copies = np.bincount(t, minlength=384)
    for _ in range(n):
        for r in range(16):
            if (copies[t[r * 28 : r * 28 + 28]] > 1).sum() > _:
                continue
            spare = np.flatnonzero(
                (copies[t] > 1)
                & (np.repeat((copies[t].reshape(16, 28) > 1).sum(1), 28) > n)
            )
            i = spare[x[t[spare]].argmin()]
            j = r * 28 + np.argmin(
                np.where(
                    copies[t[r * 28 : r * 28 + 28]] == 1,
                    x[t[r * 28 : r * 28 + 28]],
                    np.inf,
                )
            )
            if t[i] in t[r * 28 : r * 28 + 28]:
                continue
            t[[i, j]] = t[[j, i]]
    return t

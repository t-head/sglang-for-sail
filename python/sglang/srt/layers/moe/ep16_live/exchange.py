import numpy as np

from .block import cost, quota


def swap(counts, t, budget, weight=1):
    t = t.copy()
    q = quota(counts, t, 48)
    for _ in range(budget):
        w = weight * cost(q) + (1 - weight) * q
        loads = w.reshape(16, 28).sum(1)
        copies = np.bincount(t, minlength=384)
        hot = loads.argmax()
        i = np.flatnonzero((np.arange(448) // 28 == hot) & (copies[t] == 1))
        j = np.flatnonzero((np.arange(448) // 28 != hot) & (copies[t] == 1))
        if not len(i) or not len(j):
            break
        a, b = np.meshgrid(i, j)
        d = w[a] - w[b]
        gap = loads[hot] - loads[b // 28]
        score = np.minimum(d, gap - d) - 0.05 * np.abs(d)
        if score.max() < 45:
            break
        ix = np.unravel_index(score.argmax(), score.shape)
        x, y = a[ix], b[ix]
        t[[x, y]] = t[[y, x]]
        q[[x, y]] = q[[y, x]]
    return t

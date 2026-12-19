"""Online window controller. Counts only. Does not move model weights or edit traces."""

import numpy as np


def logical(x, mapping):
    return np.bincount(mapping, weights=x, minlength=384)


def predict(counts, mapping):
    copies = np.bincount(mapping, minlength=384)
    assert copies.min() >= 1
    return (counts / copies)[mapping].reshape(16, 28)


def score(rows):
    # prioritize peak rank, then tails. Fractional counts are expected values.
    x = rows.sum(1)
    return x.max() + 0.1 * x.std()


def plan(counts, mapping, budget=4):
    """Only replace redundant slots. A logical expert must still have a copy.
    A rank cannot host two copies of one expert. Return planned slot edits.
    The caller must migrate both projections and packed scales before publishing.
    """
    new = mapping.copy()
    for _ in range(budget):
        rows = predict(counts, new)
        hot = rows.sum(1).argmax()
        current = score(rows)
        c = np.bincount(new, minlength=384)
        spare = np.flatnonzero((c[new] > 1) & (np.arange(448) // 28 != hot))
        targets = new.reshape(16, 28)[hot, rows[hot].argsort()[-6:]]
        src, dst = np.meshgrid(targets, spare)
        src, dst = src.ravel(), dst.ravel()
        allow = (new.reshape(16, 28)[dst // 28] != src[:, None]).all(1)
        src, dst = src[allow], dst[allow]
        if not len(dst):
            break
        owners = np.zeros((384, 16), dtype=float)
        owners[new, np.arange(448) // 28] = 1
        prev = new[dst]
        z = (
            rows.sum(1)
            + owners[prev] * (counts[prev] / (c[prev] * (c[prev] - 1)))[:, None]
            - owners[src] * (counts[src] / (c[src] * (c[src] + 1)))[:, None]
        )
        z[np.arange(len(dst)), dst // 28] += counts[src] / (c[src] + 1) - counts[
            prev
        ] / (c[prev] - 1)
        scores = z.max(1) + 0.1 * z.std(1)
        i = scores.argmin()
        if scores[i] >= current - 0.5:
            break
        new[dst[i]] = src[i]
        assert np.isclose(scores[i], score(predict(counts, new)))
    return new

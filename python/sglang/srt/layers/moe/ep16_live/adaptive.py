"""Build an immutable assignment lookup for the next window. Inputs are prior traffic counts only."""

import numpy as np


def table(base, new, rank):
    # Leave unchanged logical experts on the model's original replica. Use a
    # permutation of source rows to avoid speculation-width and source correlation.
    out = np.broadcast_to(np.arange(449), (256, 449)).copy()
    out[:, 448] = -1
    for e in np.unique(np.r_[base[base != new], new[base != new]]):
        old = np.flatnonzero(base == e)
        live = np.flatnonzero(new == e)
        assert len(live) > 0
        perm = np.random.default_rng(int(e) * 16 + rank).permutation(256)
        out[:, old] = live[(perm[:, None] + rank) % len(live)]
    assert (new[out[:, :448]] == base[None]).all()
    assert (out[:, 448] == -1).all()
    return out

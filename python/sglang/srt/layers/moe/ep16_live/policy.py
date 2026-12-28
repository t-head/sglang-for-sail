import numpy as np

from .block import quota
from .exchange import swap
from .flexible import relax, spread
from .online import plan


def load(t, c):
    q = quota(c, t, 48).reshape(16, 28)
    # Smooth costs around the two tile boundaries over a range of +/- 8%.
    p = q.copy()
    for rows, w in ((256, 84), (128, 48), (64, 20)):
        p += w * (
            np.floor(q / rows) + np.minimum((q % rows) / np.maximum(2, q * 0.16), 1)
        )
    return p.sum(1), q.sum(1)


def choose(c, base):
    old = swap(c, plan(c, base, 16), 4)
    flex = relax(c, plan(c, spread(c, base), 16), 8)
    a, x = load(old, c)
    b, y = load(flex, c)

    def f(a, x):
        return a.max() + x.max() + a.std() * 0.5

    return old, flex, 1 - f(b, y) / f(a, x)

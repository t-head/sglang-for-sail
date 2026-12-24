"""One switch from two disjoint, exact-size calibration waves. No prior routing data is read."""

import numpy as np

# Sample 16 graph steps per shape and switch after both full waves.
TRAIN = tuple(range(192, 493, 20))
LIMIT = 640
SIZES = (256, 1024)


class Windows:
    def __init__(self):
        self.ordinal = [0, 0]
        self.counts = np.zeros((2, 40, 448), dtype=np.int32)
        self.samples = [0, 0]
        self.last_pass = -1

    def advance(self, global_sizes, batch, pass_id):
        if not isinstance(global_sizes, (list, tuple)) or len(global_sizes) != 16:
            return None
        if global_sizes[0] not in (64, 256) or any(
            v != global_sizes[0] for v in global_sizes
        ):
            return None
        assert batch == global_sizes[0]
        q = 0 if batch == 64 else 1
        if self.ordinal[q] == LIMIT:
            return None
        if q == 1:
            assert self.ordinal[0] == LIMIT, "missing complete 64 calibration wave"
        assert type(pass_id) is int and pass_id > self.last_pass
        self.last_pass = pass_id
        self.ordinal[q] += 1
        step = self.ordinal[q]
        return (q, step) if step in TRAIN or step == LIMIT else None

    def record(self, choice, ids):
        q, step = choice
        assert step == self.ordinal[q] == TRAIN[self.samples[q]]
        assert ids.shape == (40, SIZES[q], 6) and ids.dtype == np.int64
        assert 0 <= ids.min() and ids.max() < 448
        for j in range(40):
            self.counts[q, j] += np.bincount(ids[j].ravel(), minlength=448)
        self.samples[q] += 1

    def validate(self, rank):
        assert self.ordinal == [LIMIT, LIMIT]
        assert self.samples == [len(TRAIN), len(TRAIN)]
        for q, size in enumerate(SIZES):
            assert (self.counts[q].sum(1) == len(TRAIN) * size * 6).all()
        assert 0 <= rank < 16


def mix(nodes):
    """Keep units at 256 rows per source; each window contains exactly 16 collective frames."""
    assert nodes.shape == (2, 40, 2, 448) and nodes.dtype == np.int32
    assert nodes.min() >= 0
    for i, n in enumerate(SIZES):
        assert (nodes[i].sum(-1) == 16 * 8 * n * 6).all()
    small = nodes[0].astype(np.float64)
    big = nodes[1].astype(np.float64) / 4.0
    both = 0.375 * small + 0.625 * big
    mid = 0.5 * (small + big)
    for x in [small, mid, big, both]:
        assert (x.sum(-1) == 16 * 8 * 256 * 6).all()
    return both, {256: small, 512: mid, 1024: big}
